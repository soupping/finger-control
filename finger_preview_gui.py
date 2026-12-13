#!/usr/bin/env python3
"""PySide6 real-time preview: Phone camera + MediaPipe skeleton | MuJoCo CAD digital twin (IMU-driven).

Left pane:  Live OpenCV video feed (default /dev/video2 from phone via scrcpy)
            with full MediaPipe 21-landmark hand skeleton overlay and selected-finger highlight.
Right pane: Interactive 3D MuJoCo digital twin using the real 24-mesh CAD model
            (simulation/models/finger.xml), driven in real time by the ROS 2 pure-IMU
            estimator (/finger/imu_chain/state) over SSH to the finger-ros container.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from finger_selection import (
    FingerSelector,
    HandObservation,
    five_finger_palm_ready,
    pick_finger_at,
)
from hand_simulation import FINGER_JOINTS, RobotLinkageMapper
from kinematics_ik import (
    DEFAULT_HOME_Q_DEG,
    FingerKinematics,
    phone_spherical_target,
    workspace_trajectory_target,
)
from phone_imu_bridge import PhoneImuServer, setup_adb_phone_bridge
from simulation.finger_sim.model import load_mujoco_model

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = "/dev/video2"
DEFAULT_MODEL = ROOT_DIR / "hand_landmarker.task"
DEFAULT_MJCF = ROOT_DIR / "simulation" / "models" / "finger.xml"
DEFAULT_SCENE = ROOT_DIR / "simulation" / "scene_config.json"

JOINT_NAMES = ("J1", "J2", "J3", "J4")
JOINT_DESC = ("J1 MCP屈伸", "J2 横扫外展", "J3 PIP屈伸", "J4 DIP屈伸")
DEFAULT_CAD_ZERO_DEG = (0.0, 0.0, 0.0, 62.0)
DEFAULT_CAD_SIGNS = (-1, -1, -1, -1)
CONFIG_PATH = Path.home() / ".config" / "finger-control" / "preview_gui.json"

# Canonical MediaPipe 21-landmark hand skeleton edges grouped by anatomical region.
PALM_CONNECTIONS = ((0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17))
FINGER_CONNECTIONS: dict[str, tuple[tuple[int, int], ...]] = {
    "thumb": ((1, 2), (2, 3), (3, 4)),
    "index": ((5, 6), (6, 7), (7, 8)),
    "middle": ((9, 10), (10, 11), (11, 12)),
    "ring": ((13, 14), (14, 15), (15, 16)),
    "pinky": ((17, 18), (18, 19), (19, 20)),
}
# OpenCV BGR colors per anatomical region.
PALM_COLOR_BGR = (210, 195, 175)
FINGER_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "thumb": (70, 190, 255),
    "index": (255, 220, 60),
    "middle": (140, 230, 70),
    "ring": (255, 130, 190),
    "pinky": (170, 120, 255),
}

CAMERA_PRESETS: dict[str, dict[str, object]] = {
    "oblique": {
        "label": "斜视 Oblique",
        "lookat": (0.0, 0.015, 0.105),
        "distance": 0.30,
        "azimuth": 145.5,
        "elevation": -14.0,
    },
    "side": {
        "label": "侧视 Side",
        "lookat": (0.0, 0.030, 0.105),
        "distance": 0.28,
        "azimuth": 180.0,
        "elevation": -8.0,
    },
    "front": {
        "label": "正视 Front",
        "lookat": (0.0, 0.010, 0.105),
        "distance": 0.28,
        "azimuth": 90.0,
        "elevation": -10.0,
    },
    "top": {
        "label": "俯视 Top",
        "lookat": (0.0, 0.030, 0.105),
        "distance": 0.32,
        "azimuth": 180.0,
        "elevation": -82.0,
    },
}


# ---------------------------------------------------------------- pure helpers

def imu_bench_to_cad_rad(
    imu_rad: list[float | None] | tuple[float | None, ...],
    cad_offset_rad: list[float] | tuple[float, ...] | None = None,
    signs: list[int] | tuple[int, ...] | None = None,
) -> list[float | None]:
    """Convert /finger/imu_chain/state bench-FWD radians to MuJoCo CAD joint radians.

    Default without offset matches pose_planner.py (q_cad = -q_imu). When CAD rest
    pose differs from real mechanical zero, q_cad = cad_offset_rad + sign * q_imu.
    """
    offsets = cad_offset_rad if cad_offset_rad is not None else (0.0,) * len(imu_rad)
    dir_signs = signs if signs is not None else DEFAULT_CAD_SIGNS
    out: list[float | None] = []
    for idx, val in enumerate(imu_rad):
        if val is None or not math.isfinite(val):
            out.append(None)
        else:
            off = float(offsets[idx]) if idx < len(offsets) else 0.0
            sgn = int(dir_signs[idx]) if idx < len(dir_signs) else -1
            out.append(off + sgn * float(val))
    return out


def rotate_frame(cv2, frame_bgr: np.ndarray, rotate_deg: int) -> np.ndarray:
    """Rotate a BGR frame clockwise by 0, 90, 180, or 270 degrees."""
    deg = int(rotate_deg) % 360
    if deg == 90:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame_bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame_bgr


def parse_imu_relay_line(line: str) -> dict | None:
    """Parse one JSONL line from tools/imu_state_relay.py; return None on noise."""
    text = line.strip()
    if not text or not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) and "type" in obj else None


class PoseTrackingController:
    """Pure state machine for idle / single-shot / continuous pose dispatch."""

    def __init__(self, stream_hz: float = 15.0):
        if not math.isfinite(stream_hz) or stream_hz <= 0.0:
            raise ValueError("stream_hz must be positive and finite")
        self.mode = "idle"  # "idle" | "single" | "continuous"
        self._period = 1.0 / float(stream_hz)
        self._last_send_s = -math.inf
        self._streaming_active = False

    def set_mode(self, mode: str) -> list[dict]:
        if mode not in ("idle", "single", "continuous"):
            raise ValueError(f"Unsupported tracking mode: {mode!r}")
        cmds: list[dict] = []
        if self._streaming_active and mode != "continuous":
            self._streaming_active = False
            cmds.append({"cmd": "release"})
        self.mode = mode
        if mode != "continuous":
            self._last_send_s = -math.inf
        return cmds

    def trigger_single(
        self, telemetry: CameraTelemetry | None
    ) -> tuple[list[dict], str, tuple[float, float, float, float] | None]:
        """Capture one valid pose from telemetry and dispatch a single /finger/pose/target move."""
        cmds = self.set_mode("single")
        if telemetry is None:
            return cmds, "无相机画面，无法单次捕获", None
        if telemetry.selection_state == "locked" and telemetry.target_deg is not None:
            deg = telemetry.target_deg
            label = f"{telemetry.handedness or ''} {telemetry.finger or ''}".strip()
        elif telemetry.preview_deg is not None:
            deg = telemetry.preview_deg
            label = f"{telemetry.handedness or ''} {telemetry.finger or 'index'}(预览)".strip()
        else:
            return cmds, "需五指完整入镜并识别有效姿态后再点击单次捕获", None
        if len(deg) != 4 or not all(math.isfinite(v) for v in deg):
            return cmds, "当前姿态含无效数值，取消下发", None
        vals = [round(float(v), 3) for v in deg]
        cmds.append({"cmd": "target", "deg": vals})
        msg = (
            f"单次捕获下发 ({label}): "
            f"[{vals[0]:+.1f}, {vals[1]:+.1f}, {vals[2]:+.1f}, {vals[3]:+.1f}]°"
        )
        return cmds, msg, tuple(vals)

    def on_telemetry(self, telemetry: CameraTelemetry | None, now_s: float) -> dict | None:
        """Emit /finger/pose/stream updates or immediate release when in continuous mode."""
        if self.mode != "continuous":
            return None
        ready = (
            telemetry is not None
            and telemetry.selection_state == "locked"
            and telemetry.target_deg is not None
            and telemetry.palm_ok
            and len(telemetry.target_deg) == 4
            and all(math.isfinite(v) for v in telemetry.target_deg)
        )
        if not ready:
            if self._streaming_active:
                self._streaming_active = False
                return {"cmd": "release"}
            return None
        if not self._streaming_active or (now_s - self._last_send_s >= self._period):
            self._streaming_active = True
            self._last_send_s = now_s
            assert telemetry is not None and telemetry.target_deg is not None
            return {"cmd": "stream", "deg": [round(float(v), 3) for v in telemetry.target_deg]}
        return None

    def emergency_stop(self) -> list[dict]:
        self._streaming_active = False
        self._last_send_s = -math.inf
        self.mode = "idle"
        return [{"cmd": "stop"}]


def hand_observations_from_result(result) -> list[HandObservation]:
    observations: list[HandObservation] = []
    for image_points, world_points, categories in zip(
        result.hand_landmarks, result.hand_world_landmarks, result.handedness
    ):
        if categories:
            observations.append(HandObservation(
                handedness=categories[0].category_name,
                image_landmarks=tuple((p.x, p.y, p.z) for p in image_points),
                world_landmarks=tuple((p.x, p.y, p.z) for p in world_points),
            ))
    return observations


def draw_hand_skeleton(
    cv2,
    frame_bgr: np.ndarray,
    observations: list[HandObservation],
    selection,
    target_deg: tuple[float, float, float, float] | None,
    show_skeleton: bool = True,
) -> None:
    """Draw full 21-landmark MediaPipe hand skeletons plus selected-finger highlight."""
    height, width = frame_bgr.shape[:2]
    scale = max(0.7, min(width, height) / 720.0)
    line_w = max(2, int(round(2.5 * scale)))
    dot_r = max(3, int(round(4.0 * scale)))

    if show_skeleton:
        for obs in observations:
            pts = [
                (
                    max(0, min(width - 1, int(round(p[0] * (width - 1))))),
                    max(0, min(height - 1, int(round(p[1] * (height - 1))))),
                )
                for p in obs.image_landmarks
            ]
            for a, b in PALM_CONNECTIONS:
                cv2.line(frame_bgr, pts[a], pts[b], PALM_COLOR_BGR, line_w, cv2.LINE_AA)
            # Subtle 5-finger palm arch fill edge (1-5-9-13-17) to emphasize 5-finger base frame
            palm_ok = five_finger_palm_ready(obs)
            arch_color = (115, 220, 175) if palm_ok else (110, 130, 180)
            for a, b in ((1, 5), (5, 9), (9, 13), (13, 17)):
                cv2.line(frame_bgr, pts[a], pts[b], arch_color, max(1, line_w - 1), cv2.LINE_AA)
            for fname, edges in FINGER_CONNECTIONS.items():
                color = FINGER_COLORS_BGR[fname]
                for a, b in edges:
                    cv2.line(frame_bgr, pts[a], pts[b], color, line_w, cv2.LINE_AA)
            # Draw joint dots with dark outline for crisp contrast
            for idx, pt in enumerate(pts):
                if idx == 0:
                    color = (240, 240, 240)
                elif idx <= 4:
                    color = FINGER_COLORS_BGR["thumb"]
                elif idx <= 8:
                    color = FINGER_COLORS_BGR["index"]
                elif idx <= 12:
                    color = FINGER_COLORS_BGR["middle"]
                elif idx <= 16:
                    color = FINGER_COLORS_BGR["ring"]
                else:
                    color = FINGER_COLORS_BGR["pinky"]
                cv2.circle(frame_bgr, pt, dot_r + 1, (20, 20, 24), -1, cv2.LINE_AA)
                cv2.circle(frame_bgr, pt, dot_r, color, -1, cv2.LINE_AA)
                if idx in (4, 8, 12, 16, 20):
                    cv2.circle(frame_bgr, pt, dot_r + 3, color, 1, cv2.LINE_AA)
            # Handedness + 5-finger palm-base readiness tag near wrist
            wx, wy = pts[0]
            label = f"{obs.handedness} {'5F-OK' if palm_ok else 'no-5F'}"
            tx = max(8, min(width - 110, wx - 25))
            ty = max(24, min(height - 10, wy + 24))
            cv2.putText(frame_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.50 * scale, (15, 15, 18), 3, cv2.LINE_AA)
            cv2.putText(frame_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.50 * scale, (145, 245, 185) if palm_ok else (225, 205, 160), 1, cv2.LINE_AA)

    # Highlight candidate / locked finger chain
    if selection is not None and selection.observation is not None and selection.finger is not None:
        tracked = selection.state == "locked" and target_deg is not None
        hi_color = (90, 245, 120) if tracked else (0, 215, 255)
        landmarks = selection.observation.image_landmarks
        fpts = [
            (
                max(0, min(width - 1, int(round(landmarks[i][0] * (width - 1))))),
                max(0, min(height - 1, int(round(landmarks[i][1] * (height - 1))))),
            )
            for i in FINGER_JOINTS[selection.finger]
        ]
        for a, b in zip(fpts, fpts[1:]):
            cv2.line(frame_bgr, a, b, (16, 16, 20), line_w + 5, cv2.LINE_AA)
            cv2.line(frame_bgr, a, b, hi_color, line_w + 2, cv2.LINE_AA)
        for pt in fpts:
            cv2.circle(frame_bgr, pt, dot_r + 3, (16, 16, 20), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, pt, dot_r + 1, hi_color, -1, cv2.LINE_AA)


# --------------------------------------------------------------- scrcpy helper

class ScrcpyManager:
    """Manage an optional background scrcpy --v4l2-sink phone camera stream."""

    def __init__(self, video_dev: str = "/dev/video2", camera_id: str = "0",
                 size: str = "1280x720", fps: int = 30):
        self.video_dev = video_dev
        self.camera_id = str(camera_id)
        self.size = size
        self.fps = int(fps)
        self._proc: subprocess.Popen | None = None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> tuple[bool, str]:
        if self.is_running():
            return True, f"scrcpy 已运行 ({self.video_dev})"
        if not shutil.which("scrcpy") or not shutil.which("adb"):
            return False, "未找到 scrcpy 或 adb"
        if not Path(self.video_dev).exists():
            return False, f"{self.video_dev} 不存在（请先 modprobe v4l2loopback）"
        adb = subprocess.run(["adb", "get-state"], capture_output=True, text=True, timeout=3)
        if adb.returncode != 0:
            return False, "未检测到已授权的 ADB 手机设备"
        cmd = [
            "scrcpy",
            "--video-source=camera",
            f"--camera-id={self.camera_id}",
            f"--camera-size={self.size}",
            f"--camera-fps={self.fps}",
            "--no-audio",
            "--no-playback",
            f"--v4l2-sink={self.video_dev}",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Brief readiness check
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() if self._proc.stderr else "").strip()
                self._proc = None
                return False, f"scrcpy 启动失败: {err[-180:] if err else 'unknown error'}"
            time.sleep(0.15)
        return True, f"手机后置相机已推流到 {self.video_dev} ({self.size}@{self.fps})"

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
        finally:
            if self._proc.stderr:
                try:
                    self._proc.stderr.close()
                except OSError:
                    pass
            self._proc = None


# --------------------------------------------------------------- worker threads

@dataclass
class CameraTelemetry:
    fps: float
    width: int
    height: int
    hand_count: int
    selection_state: str
    handedness: str | None
    finger: str | None
    cycles: int
    target_deg: tuple[float, float, float, float] | None
    preview_deg: tuple[float, float, float, float] | None
    raw_angles_deg: tuple[float, float, float, float] | None
    source_label: str
    palm_ok: bool = False
    clamped_axes: tuple[bool, bool, bool, bool] = (False, False, False, False)
    observations: tuple[HandObservation, ...] = ()
    zero_calibrated: bool = False


class CameraWorker(QtCore.QThread):
    frame_ready = QtCore.Signal(QtGui.QImage, object)
    status_changed = QtCore.Signal(str, bool)  # message, is_ok

    def __init__(self, source: str, model_path: Path, scene_path: Path,
                 hand_filter: str | None = None, rotate_deg: int = 0, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._source = source
        self._model_path = model_path
        self._scene_path = scene_path
        self._hand_filter = hand_filter
        self._stop_evt = threading.Event()
        self._reconnect_evt = threading.Event()
        self._reset_selector = False
        self._calibrate_zero = False
        self._clear_zero = False
        self._pending_click: tuple[float, float] | None = None
        self._pending_finger: tuple[str | None, str] | None = None
        self._show_skeleton = True
        self._mirror = False
        self._rotate_deg = int(rotate_deg) % 360
        self._paused = False

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            changed = self._paused != bool(paused)
            self._paused = bool(paused)
        if changed:
            self._reconnect_evt.set()

    def set_show_skeleton(self, enabled: bool) -> None:
        with self._lock:
            self._show_skeleton = bool(enabled)

    def set_mirror(self, enabled: bool) -> None:
        with self._lock:
            self._mirror = bool(enabled)

    def set_rotate_deg(self, deg: int) -> None:
        with self._lock:
            self._rotate_deg = int(deg) % 360

    def request_reset_selection(self) -> None:
        with self._lock:
            self._reset_selector = True
            self._clear_zero = True
            self._pending_click = None
            self._pending_finger = None

    def request_calibrate_zero(self) -> None:
        with self._lock:
            self._calibrate_zero = True
            self._clear_zero = False

    def request_clear_zero(self) -> None:
        with self._lock:
            self._clear_zero = True
            self._calibrate_zero = False

    def request_select_at(self, norm_x: float, norm_y: float) -> None:
        with self._lock:
            self._pending_click = (float(norm_x), float(norm_y))
            self._pending_finger = None

    def request_select_finger(self, finger: str, handedness: str | None = None) -> None:
        with self._lock:
            self._pending_finger = (handedness, str(finger))
            self._pending_click = None

    def set_source(self, source: str) -> None:
        with self._lock:
            self._source = source.strip()
        self._reconnect_evt.set()

    def stop(self) -> None:
        self._stop_evt.set()
        self._reconnect_evt.set()

    def run(self) -> None:
        try:
            import cv2
            import mediapipe as mp
        except Exception as exc:  # noqa: BLE001
            self.status_changed.emit(f"OpenCV/MediaPipe 加载失败: {exc}", False)
            return

        if not self._model_path.is_file():
            self.status_changed.emit(f"缺少模型文件: {self._model_path}", False)
            return

        mapper = RobotLinkageMapper()
        preview_mapper = RobotLinkageMapper()
        selector = FingerSelector(hand=self._hand_filter)
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=self._model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )

        with vision.HandLandmarker.create_from_options(options) as landmarker:
            started_ns = time.monotonic_ns()
            last_timestamp_ms = -1

            while not self._stop_evt.is_set():
                self._reconnect_evt.clear()
                with self._lock:
                    src_str = self._source
                    is_paused = self._paused
                if is_paused:
                    self.status_changed.emit("非视觉模式 · 已暂停相机推流以节省 USB/CPU", False)
                    self._reconnect_evt.wait(0.35)
                    continue
                source = int(src_str) if src_str.isdecimal() else src_str
                is_video_file = (
                    isinstance(source, str)
                    and "://" not in source
                    and not source.startswith("/dev/video")
                    and Path(source).is_file()
                )
                self.status_changed.emit(f"正在连接视频源 {src_str} ...", False)
                capture = cv2.VideoCapture(source, cv2.CAP_ANY)
                if not capture.isOpened():
                    capture.release()
                    self.status_changed.emit(f"等待视频源 {src_str}（请确认手机推流已开启）", False)
                    self._reconnect_evt.wait(1.2)
                    continue

                self.status_changed.emit(f"视频源已连接: {src_str}", True)
                fps_t0 = time.monotonic()
                fps_frames = 0
                fps_val = 0.0
                consecutive_fails = 0

                try:
                    while not self._stop_evt.is_set() and not self._reconnect_evt.is_set():
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            if is_video_file:
                                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                continue
                            consecutive_fails += 1
                            if consecutive_fails >= 15:
                                self.status_changed.emit(f"视频流中断，正在重连 {src_str} ...", False)
                                break
                            time.sleep(0.03)
                            continue
                        consecutive_fails = 0

                        with self._lock:
                            rotate_deg = self._rotate_deg
                            mirror = self._mirror
                            show_skel = self._show_skeleton
                            do_reset = self._reset_selector
                            do_zero = self._calibrate_zero
                            do_clear_zero = self._clear_zero
                            pending_click = self._pending_click
                            pending_finger = self._pending_finger
                            self._reset_selector = False
                            self._calibrate_zero = False
                            self._clear_zero = False
                            self._pending_click = None
                            self._pending_finger = None

                        if rotate_deg:
                            frame = rotate_frame(cv2, frame, rotate_deg)
                        if mirror:
                            frame = cv2.flip(frame, 1)
                        if do_reset:
                            selector.reset()
                            mapper.reset(clear_zero=True)
                            preview_mapper.reset(clear_zero=True)
                        elif do_clear_zero:
                            mapper.clear_zero()
                            preview_mapper.clear_zero()

                        now_ms = (time.monotonic_ns() - started_ns) // 1_000_000
                        timestamp_ms = max(last_timestamp_ms + 1, now_ms)
                        last_timestamp_ms = timestamp_ms
                        now_s = timestamp_ms / 1000.0

                        rgb_for_mp = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_for_mp)
                        result = landmarker.detect_for_video(mp_img, timestamp_ms)
                        observations = hand_observations_from_result(result)

                        if pending_click is not None:
                            hit = pick_finger_at(
                                observations, pending_click[0], pending_click[1],
                                hand=self._hand_filter,
                            )
                            if hit is not None:
                                selection = selector.select(observations, hit[0], hit[1], now_s)
                                mapper.reset()
                            else:
                                selection = selector.update(observations, now_s)
                        elif pending_finger is not None:
                            req_hand, req_finger = pending_finger
                            target_hand = req_hand or self._hand_filter
                            if target_hand is None and observations:
                                target_hand = observations[0].handedness
                            if target_hand is not None and observations:
                                selection = selector.select(observations, target_hand, req_finger, now_s)
                                mapper.reset()
                            else:
                                selection = selector.update(observations, now_s)
                        else:
                            selection = selector.update(observations, now_s)
                            if selection.state == "searching":
                                mapper.reset()

                        target_deg = None
                        preview_deg = None
                        raw_angles = None
                        clamped_axes = (False, False, False, False)
                        palm_ok = False

                        if selection.state == "locked" and selection.observation is not None and selection.finger:
                            palm_ok = five_finger_palm_ready(selection.observation)
                            if palm_ok:
                                try:
                                    mapped = mapper.map_landmarks(
                                        selection.observation.world_landmarks,
                                        selection.observation.handedness,
                                        selection.finger,
                                        now_s,
                                    )
                                    if do_zero:
                                        z_off = mapper.calibrate_zero()
                                        if z_off is not None:
                                            preview_mapper.set_zero_offset(z_off)
                                            mapped = mapper.map_landmarks(
                                                selection.observation.world_landmarks,
                                                selection.observation.handedness,
                                                selection.finger,
                                                now_s,
                                            )
                                    target_deg = mapped.bench_deg
                                    ra = mapped.raw_angles
                                    raw_angles = (ra.mcp, ra.abduction, ra.pip, ra.dip)
                                    clamped_axes = mapped.clamped_axes
                                except ValueError:
                                    target_deg = None
                        elif observations:
                            obs0 = observations[0]
                            palm_ok = five_finger_palm_ready(obs0)
                            preview_finger = selection.finger or "index"
                            if palm_ok:
                                try:
                                    mapped = preview_mapper.map_landmarks(
                                        obs0.world_landmarks,
                                        obs0.handedness,
                                        preview_finger,
                                        now_s,
                                    )
                                    if do_zero:
                                        z_off = preview_mapper.calibrate_zero()
                                        if z_off is not None:
                                            mapper.set_zero_offset(z_off)
                                            mapped = preview_mapper.map_landmarks(
                                                obs0.world_landmarks,
                                                obs0.handedness,
                                                preview_finger,
                                                now_s,
                                            )
                                    preview_deg = mapped.bench_deg
                                    ra = mapped.raw_angles
                                    raw_angles = (ra.mcp, ra.abduction, ra.pip, ra.dip)
                                    clamped_axes = mapped.clamped_axes
                                except ValueError:
                                    pass
                        else:
                            preview_mapper.reset()

                        draw_hand_skeleton(
                            cv2, frame, observations, selection, target_deg, show_skeleton=show_skel
                        )

                        fps_frames += 1
                        now_mono = time.monotonic()
                        if now_mono - fps_t0 >= 0.5:
                            fps_val = fps_frames / (now_mono - fps_t0)
                            fps_t0 = now_mono
                            fps_frames = 0

                        rgb_out = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        h, w, ch = rgb_out.shape
                        qimg = QtGui.QImage(
                            rgb_out.data, w, h, ch * w, QtGui.QImage.Format.Format_RGB888
                        ).copy()

                        tel = CameraTelemetry(
                            fps=fps_val,
                            width=w,
                            height=h,
                            hand_count=len(observations),
                            selection_state=selection.state,
                            handedness=selection.handedness,
                            finger=selection.finger,
                            cycles=selection.cycles,
                            target_deg=target_deg,
                            preview_deg=preview_deg,
                            raw_angles_deg=raw_angles,
                            source_label=src_str,
                            palm_ok=palm_ok,
                            clamped_axes=clamped_axes,
                            observations=tuple(observations),
                            zero_calibrated=any(abs(v) > 1e-6 for v in mapper.zero_offset_deg),
                        )
                        self.frame_ready.emit(qimg, tel)
                finally:
                    capture.release()


class ImuWorker(QtCore.QThread):
    """Stream real /finger/imu_chain/state & diagnostics from finger-ros over SSH."""

    state_ready = QtCore.Signal(dict)
    diag_ready = QtCore.Signal(dict)
    status_changed = QtCore.Signal(str, bool)

    def __init__(
        self,
        mode: str = "ssh",
        ssh_host: str = "finger-ros",
        ros_domain_id: int = 42,
        rmw: str = "rmw_fastrtps_cpp",
        state_topic: str = "/finger/imu_chain/state",
        diag_topic: str = "/finger/imu_chain/diagnostics",
        parent=None,
    ):
        super().__init__(parent)
        self._mode = mode
        self._ssh_host = ssh_host
        self._ros_domain_id = ros_domain_id
        self._rmw = rmw
        self._state_topic = state_topic
        self._diag_topic = diag_topic
        self._stop_evt = threading.Event()
        self._reconnect_evt = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()

    def request_reconnect(self) -> None:
        self._reconnect_evt.set()
        self._terminate_proc()

    def stop(self) -> None:
        self._stop_evt.set()
        self._reconnect_evt.set()
        self._terminate_proc()

    def _terminate_proc(self) -> None:
        with self._proc_lock:
            proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
        except OSError:
            pass

    def _build_command(self) -> list[str]:
        relay_args = (
            f"--state-topic {shlex.quote(self._state_topic)} "
            f"--diag-topic {shlex.quote(self._diag_topic)} "
            "--max-hz 50 --exit-on-stdin-eof"
        )
        if self._mode == "ssh":
            remote = (
                f"export ROS_DOMAIN_ID={int(self._ros_domain_id)} "
                f"RMW_IMPLEMENTATION={shlex.quote(self._rmw)} && "
                "source /ws/ros2_ws/install/setup.bash && "
                f"exec python3 -u /ws/tools/imu_state_relay.py {relay_args}"
            )
            return [
                "ssh", "-T",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=5",
                "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=2",
                self._ssh_host,
                remote,
            ]
        return [
            sys.executable, "-u", str(ROOT_DIR / "tools" / "imu_state_relay.py"),
            "--state-topic", self._state_topic,
            "--diag-topic", self._diag_topic,
            "--max-hz", "50",
            "--exit-on-stdin-eof",
        ]

    def _run_mock(self) -> None:
        self.status_changed.emit("IMU 模拟模式 (mock)", True)
        t0 = time.monotonic()
        while not self._stop_evt.is_set():
            t = time.monotonic() - t0
            pos = [
                math.radians(22.0 + 18.0 * math.sin(1.2 * t)),
                math.radians(10.0 * math.sin(0.8 * t)),
                math.radians(28.0 + 22.0 * math.sin(1.2 * t - 0.35)),
                math.radians(20.0 + 18.0 * math.sin(1.2 * t - 0.70)),
            ]
            vel = [
                math.radians(18.0 * 1.2 * math.cos(1.2 * t)),
                math.radians(10.0 * 0.8 * math.cos(0.8 * t)),
                math.radians(22.0 * 1.2 * math.cos(1.2 * t - 0.35)),
                math.radians(18.0 * 1.2 * math.cos(1.2 * t - 0.70)),
            ]
            now = time.time_ns()
            self.state_ready.emit({
                "type": "imu_state",
                "coord": "bench_fwd",
                "stamp_ns": now,
                "recv_ns": now,
                "names": list(JOINT_NAMES),
                "position_rad": pos,
                "velocity_rad_s": vel,
                "valid": [True, True, True, True],
            })
            time.sleep(0.02)

    def run(self) -> None:
        if self._mode == "mock":
            self._run_mock()
            return

        while not self._stop_evt.is_set():
            self._reconnect_evt.clear()
            label = f"SSH({self._ssh_host})" if self._mode == "ssh" else "本地 ROS 2"
            self.status_changed.emit(f"正在通过 {label} 连接 IMU 估计器...", False)
            cmd = self._build_command()
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                self.status_changed.emit(f"{label} 启动失败: {exc}", False)
                self._reconnect_evt.wait(2.0)
                continue

            with self._proc_lock:
                self._proc = proc

            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if self._stop_evt.is_set() or self._reconnect_evt.is_set():
                        break
                    msg = parse_imu_relay_line(raw_line)
                    if msg is None:
                        continue
                    mtype = msg.get("type")
                    if mtype == "relay_ready":
                        self.status_changed.emit(
                            f"已连接 {label} · 等待 {self._state_topic} 数据", True
                        )
                    elif mtype == "imu_state":
                        self.state_ready.emit(msg)
                    elif mtype == "imu_diag":
                        self.diag_ready.emit(msg)
            finally:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                err = ""
                if proc.stderr:
                    try:
                        err = proc.stderr.read().strip()
                        proc.stderr.close()
                    except OSError:
                        pass
                if proc.stdout:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
                with self._proc_lock:
                    self._proc = None

            if self._stop_evt.is_set():
                break
            if err:
                short = err.splitlines()[-1][:100]
                self.status_changed.emit(f"{label} 已断开 ({short})，2 秒后重连...", False)
            else:
                self.status_changed.emit(f"{label} 已断开，2 秒后重连...", False)
            self._reconnect_evt.wait(2.0)


class PoseCommandWorker(QtCore.QThread):
    """Send single-shot (/finger/pose/target) and continuous (/finger/pose/stream) commands."""

    reply_ready = QtCore.Signal(dict)
    status_changed = QtCore.Signal(str, bool)

    def __init__(
        self,
        mode: str = "ssh",
        ssh_host: str = "finger-ros",
        ros_domain_id: int = 42,
        rmw: str = "rmw_fastrtps_cpp",
        parent=None,
    ):
        super().__init__(parent)
        self._mode = mode
        self._ssh_host = ssh_host
        self._ros_domain_id = ros_domain_id
        self._rmw = rmw
        self._stop_evt = threading.Event()
        self._reconnect_evt = threading.Event()
        self._queue: queue.Queue[dict] = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()

    def send_command(self, payload: dict) -> None:
        # Collapse queued redundant stream updates so latest pose always wins without backlog.
        if payload.get("cmd") == "stream":
            drained: list[dict] = []
            while True:
                try:
                    item = self._queue.get_nowait()
                    if item.get("cmd") != "stream":
                        drained.append(item)
                except queue.Empty:
                    break
            for item in drained:
                self._queue.put(item)
        self._queue.put(payload)

    def stop(self) -> None:
        self._stop_evt.set()
        self._reconnect_evt.set()
        self._queue.put({"cmd": "__shutdown__"})
        self._terminate_proc()

    def _terminate_proc(self) -> None:
        with self._proc_lock:
            proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
        except OSError:
            pass

    def _build_command(self) -> list[str]:
        if self._mode == "ssh":
            remote = (
                f"export ROS_DOMAIN_ID={int(self._ros_domain_id)} "
                f"RMW_IMPLEMENTATION={shlex.quote(self._rmw)} && "
                "source /ws/ros2_ws/install/setup.bash && "
                "exec python3 -u /ws/tools/pose_command_relay.py --exit-on-stdin-eof"
            )
            return [
                "ssh", "-T",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=5",
                "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=2",
                self._ssh_host,
                remote,
            ]
        return [
            sys.executable, "-u", str(ROOT_DIR / "tools" / "pose_command_relay.py"),
            "--exit-on-stdin-eof",
        ]

    def _run_mock(self) -> None:
        self.status_changed.emit("机械手指令通道: mock 模拟就绪", True)
        while not self._stop_evt.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item.get("cmd") == "__shutdown__":
                break
            self.reply_ready.emit({"type": "cmd_ack", "mock": True, **item})

    def run(self) -> None:
        if self._mode == "mock":
            self._run_mock()
            return

        label = f"SSH({self._ssh_host})" if self._mode == "ssh" else "本地 ROS 2"
        while not self._stop_evt.is_set():
            self._reconnect_evt.clear()
            self.status_changed.emit(f"正在连接指令通道 {label}...", False)
            try:
                proc = subprocess.Popen(
                    self._build_command(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                self.status_changed.emit(f"指令通道启动失败: {exc}", False)
                self._reconnect_evt.wait(2.0)
                continue

            with self._proc_lock:
                self._proc = proc

            def _read_stdout(pipe):
                try:
                    for line in pipe:
                        if self._stop_evt.is_set() or self._reconnect_evt.is_set():
                            break
                        msg = parse_imu_relay_line(line)
                        if msg is None:
                            continue
                        if msg.get("type") == "cmd_ready":
                            self.status_changed.emit(f"指令通道已连接 ({label})", True)
                        else:
                            self.reply_ready.emit(msg)
                except OSError:
                    pass

            reader = threading.Thread(target=_read_stdout, args=(proc.stdout,), daemon=True)
            reader.start()

            try:
                assert proc.stdin is not None
                while not self._stop_evt.is_set() and not self._reconnect_evt.is_set():
                    if proc.poll() is not None:
                        break
                    try:
                        item = self._queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if item.get("cmd") == "__shutdown__":
                        break
                    proc.stdin.write(json.dumps(item, allow_nan=False) + "\n")
                    proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                reader.join(timeout=1.0)
                for pipe in (proc.stdout, proc.stderr):
                    if pipe:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                with self._proc_lock:
                    self._proc = None

            if not self._stop_evt.is_set():
                self.status_changed.emit(f"指令通道 {label} 已断开，2 秒后重连...", False)
                self._reconnect_evt.wait(2.0)


# --------------------------------------------------------------- custom widgets

class VideoViewport(QtWidgets.QWidget):
    """Aspect-preserving camera viewport with clickable 5-finger skeleton overlay."""

    finger_clicked = QtCore.Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setMouseTracking(True)
        self.setToolTip("保持五指在画面内建立手掌基座；左键直接点击叠加骨骼上的手指即可锁定")
        self._pixmap: QtGui.QPixmap | None = None
        self._status_text = "等待手机摄像头视频流..."
        self._status_ok = False
        self._telemetry: CameraTelemetry | None = None
        self._image_rect = QtCore.QRectF()
        self._hover_hit: tuple[str, str] | None = None

    def set_frame(self, image: QtGui.QImage, telemetry: CameraTelemetry) -> None:
        self._pixmap = QtGui.QPixmap.fromImage(image)
        self._telemetry = telemetry
        self.update()

    def set_status(self, text: str, ok: bool, clear_pixmap: bool = False) -> None:
        self._status_text = text
        self._status_ok = ok
        if clear_pixmap:
            self._pixmap = None
            self._telemetry = None
            self._hover_hit = None
        self.update()

    def _widget_to_norm(self, pos: QtCore.QPointF) -> tuple[float, float] | None:
        r = self._image_rect
        if r.width() <= 1.0 or r.height() <= 1.0 or not r.contains(pos):
            return None
        return ((pos.x() - r.x()) / r.width(), (pos.y() - r.y()) / r.height())

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        hit: tuple[str, str] | None = None
        pt = self._widget_to_norm(event.position())
        if pt is not None and self._telemetry is not None and self._telemetry.observations:
            hit = pick_finger_at(list(self._telemetry.observations), pt[0], pt[1])
        if hit != self._hover_hit:
            self._hover_hit = hit
            self.setCursor(
                QtCore.Qt.CursorShape.PointingHandCursor
                if hit is not None
                else QtCore.Qt.CursorShape.ArrowCursor
            )
            self.update()

    def leaveEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        if self._hover_hit is not None:
            self._hover_hit = None
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pt = self._widget_to_norm(event.position())
            if pt is not None:
                self.finger_clicked.emit(pt[0], pt[1])
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor(16, 18, 22))

        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                rect.size(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            x = (rect.width() - scaled.width()) // 2
            y = (rect.height() - scaled.height()) // 2
            self._image_rect = QtCore.QRectF(x, y, scaled.width(), scaled.height())
            painter.drawPixmap(x, y, scaled)
            self._draw_hover_overlay(painter)
        else:
            self._image_rect = QtCore.QRectF()
            painter.setPen(QtGui.QColor(160, 170, 185))
            font = painter.font()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, self._status_text)

        # Top-left translucent HUD pill
        self._draw_hud(painter)
        painter.end()

    def _draw_hover_overlay(self, painter: QtGui.QPainter) -> None:
        if self._hover_hit is None or self._telemetry is None:
            return
        r = self._image_rect
        if r.width() <= 1.0 or r.height() <= 1.0:
            return
        target_side, target_finger = self._hover_hit
        for obs in self._telemetry.observations:
            if obs.handedness.title() != target_side:
                continue
            pts = [
                QtCore.QPointF(
                    r.x() + obs.image_landmarks[idx][0] * r.width(),
                    r.y() + obs.image_landmarks[idx][1] * r.height(),
                )
                for idx in FINGER_JOINTS[target_finger]
            ]
            pen = QtGui.QPen(QtGui.QColor(255, 220, 75, 235), 4.0)
            pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            for a, b in zip(pts, pts[1:]):
                painter.drawLine(a, b)
            painter.setBrush(QtGui.QColor(255, 225, 90, 230))
            for pt in pts:
                painter.drawEllipse(pt, 5.5, 5.5)
            tip = pts[-1]
            painter.setPen(QtGui.QColor(255, 238, 150))
            painter.drawText(
                QtCore.QPointF(tip.x() + 10, tip.y() - 8),
                f"点击选择 {target_side} {target_finger}",
            )
            break

    def _draw_hud(self, painter: QtGui.QPainter) -> None:
        tel = self._telemetry
        if tel is None:
            title = "手机画面 · MediaPipe 五指骨骼"
            sub = self._status_text
            dot = QtGui.QColor(240, 180, 60)
        else:
            palm_tag = "五指基座就绪" if tel.palm_ok else "请伸展五指以确立掌基座"
            state_map = {
                "searching": f"未选指 · 请用鼠标左键直接点击叠加层手指 ({palm_tag})",
                "waving": f"锁定中 {tel.handedness or ''} {tel.finger or ''} ({tel.cycles}/3)",
                "locked": f"已锁定 {tel.handedness or ''} {tel.finger or ''} · {palm_tag}",
                "lost": f"手部短暂丢失 ({tel.handedness or ''} {tel.finger or ''}) · 可重拍或重选",
            }
            state_cn = state_map.get(tel.selection_state, tel.selection_state)
            title = f"手机画面 ({tel.width}×{tel.height} @ {tel.fps:.1f} FPS) · 手数: {tel.hand_count}"
            sub = state_cn
            dot = (
                QtGui.QColor(72, 225, 130)
                if tel.selection_state == "locked" and tel.target_deg is not None
                else QtGui.QColor(65, 195, 255)
            )

        fm_title = QtGui.QFontMetrics(self.font())
        box_w = min(self.width() - 24, max(310, fm_title.horizontalAdvance(title) + 46,
                                           fm_title.horizontalAdvance(sub) + 34))
        box = QtCore.QRectF(12, 12, box_w, 52)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 36), 1))
        painter.setBrush(QtGui.QColor(14, 17, 23, 195))
        painter.drawRoundedRect(box, 8, 8)

        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(dot)
        painter.drawEllipse(QtCore.QPointF(26, 27), 5, 5)

        f1 = QtGui.QFont(self.font())
        f1.setBold(True)
        f1.setPointSize(9)
        painter.setFont(f1)
        painter.setPen(QtGui.QColor(238, 242, 248))
        painter.drawText(QtCore.QRectF(38, 16, box_w - 46, 20),
                         QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                         title)

        f2 = QtGui.QFont(self.font())
        f2.setPointSize(8)
        painter.setFont(f2)
        painter.setPen(QtGui.QColor(180, 195, 212))
        painter.drawText(QtCore.QRectF(22, 37, box_w - 30, 20),
                         QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                         sub)


class MuJoCoViewport(QtWidgets.QWidget):
    """Interactive offscreen MuJoCo CAD Digital Twin widget driven by real IMU angles."""

    def __init__(self, mjcf_path: Path, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setMouseTracking(False)
        self.setToolTip("左键拖拽旋转 · 右键/Shift+左键平移 · 滚轮缩放 · 双击重置视角")

        import mujoco

        self._mujoco = mujoco
        self._model = load_mujoco_model(mjcf_path)
        # Separate marker sites (group 4) from IMU/TCP sites (group 5) so toggling
        # IMU sites keeps the CAD finger clean without green marker overlays.
        for sid in range(self._model.nsite):
            sname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
            if sname.startswith("marker_"):
                self._model.site_group[sid] = 4
        self._data = mujoco.MjData(self._model)
        self._qadr = [self._model.joint(name).qposadr[0] for name in JOINT_NAMES]
        self._max_w = int(self._model.vis.global_.offwidth)
        self._max_h = int(self._model.vis.global_.offheight)
        self._render_w = min(720, self._max_w)
        self._render_h = min(540, self._max_h)
        self._renderer = mujoco.Renderer(self._model, height=self._render_h, width=self._render_w)

        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[0] = 1  # ground
        self._opt.geomgroup[1] = 0  # ArUco markers hidden by default for clean CAD twin
        self._opt.geomgroup[2] = 1  # 24 CAD visual STL meshes
        self._opt.geomgroup[3] = 0  # collision proxy boxes hidden
        self._opt.sitegroup[4] = 0  # marker sites hidden unless Markers toggled
        self._opt.sitegroup[5] = 1  # IMU sensor sites & tip_tcp visible

        self._imu_rad: list[float | None] = [0.0, 0.0, 0.0, 0.0]
        self._imu_deg: list[float | None] = [0.0, 0.0, 0.0, 0.0]
        self._imu_valid: list[bool] = [False, False, False, False]
        self._cad_offset_deg: list[float] = list(DEFAULT_CAD_ZERO_DEG)
        self._cad_signs: list[int] = list(DEFAULT_CAD_SIGNS)
        self._imu_live = False
        self._imu_hz = 0.0
        self._imu_status = "等待 IMU 姿态估计器数据..."
        self._ik_target_pos: tuple[float, float, float] | None = None
        self._ik_fk_pos: tuple[float, float, float] | None = None
        self._pixmap: QtGui.QPixmap | None = None
        self._dirty = True

        self._drag_btn: QtCore.Qt.MouseButton | None = None
        self._last_pos = QtCore.QPointF()

        self.apply_preset("oblique")
        self._apply_kinematics()
        self.render_now()

    def apply_preset(self, name: str) -> None:
        preset = CAMERA_PRESETS.get(name, CAMERA_PRESETS["oblique"])
        self._cam.lookat[:] = preset["lookat"]
        self._cam.distance = float(preset["distance"])
        self._cam.azimuth = float(preset["azimuth"])
        self._cam.elevation = float(preset["elevation"])
        self._dirty = True

    def set_visual_options(self, show_markers: bool | None = None,
                           show_imu_sites: bool | None = None,
                           show_collision: bool | None = None) -> None:
        if show_markers is not None:
            self._opt.geomgroup[1] = 1 if show_markers else 0
            self._opt.sitegroup[4] = 1 if show_markers else 0
        if show_imu_sites is not None:
            self._opt.sitegroup[5] = 1 if show_imu_sites else 0
        if show_collision is not None:
            self._opt.geomgroup[3] = 1 if show_collision else 0
        self._dirty = True

    def set_cad_alignment(self, offset_deg: list[float] | tuple[float, ...],
                          signs: list[int] | tuple[int, ...] | None = None) -> None:
        self._cad_offset_deg = [float(v) for v in offset_deg[:4]]
        if signs is not None:
            self._cad_signs = [1 if int(s) >= 0 else -1 for s in signs[:4]]
        self._apply_kinematics()

    def _apply_kinematics(self) -> None:
        offset_rad = [math.radians(d) for d in self._cad_offset_deg]
        cad_rad = imu_bench_to_cad_rad(self._imu_rad, offset_rad, self._cad_signs)
        for idx, q_cad in enumerate(cad_rad):
            if q_cad is not None:
                self._data.qpos[self._qadr[idx]] = q_cad
        self._mujoco.mj_forward(self._model, self._data)
        self._dirty = True

    def set_imu_pose(
        self,
        imu_rad: list[float | None],
        valid: list[bool],
        is_live: bool,
        hz: float,
        status_text: str,
    ) -> None:
        for idx in range(4):
            val = imu_rad[idx] if idx < len(imu_rad) else None
            ok = bool(valid[idx]) if idx < len(valid) else False
            if val is not None and math.isfinite(val):
                self._imu_rad[idx] = float(val)
                self._imu_deg[idx] = math.degrees(float(val))
            self._imu_valid[idx] = ok
        self._imu_live = is_live
        self._imu_hz = hz
        self._imu_status = status_text
        self._apply_kinematics()

    def set_imu_status(self, status_text: str, is_live: bool) -> None:
        self._imu_status = status_text
        self._imu_live = is_live
        self.update()

    def set_ik_markers(
        self,
        target_pos_m: tuple[float, float, float] | None,
        fk_pos_m: tuple[float, float, float] | None,
    ) -> None:
        if target_pos_m != self._ik_target_pos or fk_pos_m != self._ik_fk_pos:
            self._ik_target_pos = target_pos_m
            self._ik_fk_pos = fk_pos_m
            self._dirty = True

    def render_now(self) -> None:
        if self._renderer is None:
            return
        self._renderer.update_scene(self._data, camera=self._cam, scene_option=self._opt)
        scene = self._renderer.scene
        ident_mat = np.eye(3, dtype=float).ravel()
        for pos, radius, rgba in (
            (self._ik_target_pos, 0.007, (0.92, 0.38, 0.36, 0.88)),
            (self._ik_fk_pos, 0.005, (0.56, 0.78, 0.50, 0.92)),
        ):
            if pos is not None and scene.ngeom < scene.maxgeom:
                geom = scene.geoms[scene.ngeom]
                self._mujoco.mjv_initGeom(
                    geom,
                    int(self._mujoco.mjtGeom.mjGEOM_SPHERE),
                    np.array([radius, 0.0, 0.0], dtype=float),
                    np.array(pos, dtype=float),
                    ident_mat,
                    np.array(rgba, dtype=np.float32),
                )
                scene.ngeom += 1
        rgb = self._renderer.render()
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format.Format_RGB888).copy()
        self._pixmap = QtGui.QPixmap.fromImage(qimg)
        self._dirty = False
        self.update()

    def tick_render(self) -> None:
        if self._dirty:
            self.render_now()

    def close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ---- mouse orbit / pan / zoom ----

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        self._drag_btn = event.button()
        self._last_pos = event.position()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        self._drag_btn = None

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        self.apply_preset("oblique")
        self.render_now()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if self._drag_btn is None:
            return
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos
        mods = event.modifiers()
        if self._drag_btn == QtCore.Qt.MouseButton.LeftButton and not (
            mods & QtCore.Qt.KeyboardModifier.ShiftModifier
        ):
            self._cam.azimuth = (self._cam.azimuth - dx * 0.45) % 360.0
            self._cam.elevation = max(-89.0, min(89.0, self._cam.elevation - dy * 0.35))
        else:
            # Pan lookat in camera right / up plane
            az = math.radians(self._cam.azimuth)
            el = math.radians(self._cam.elevation)
            fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            up_world = np.array([0.0, 0.0, 1.0])
            right = np.cross(fwd, up_world)
            norm = np.linalg.norm(right)
            right = right / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
            cam_up = np.cross(right, fwd)
            pan_scale = self._cam.distance * 0.0018
            self._cam.lookat[:] = self._cam.lookat - dx * pan_scale * right + dy * pan_scale * cam_up
        self._dirty = True

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.90 if delta > 0 else 1.11
        self._cam.distance = max(0.12, min(1.20, self._cam.distance * factor))
        self._dirty = True

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor(16, 18, 22))

        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                rect.size(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            x = (rect.width() - scaled.width()) // 2
            y = (rect.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

        self._draw_hud(painter)
        painter.end()

    def _draw_hud(self, painter: QtGui.QPainter) -> None:
        any_valid = any(self._imu_valid)
        if self._imu_live and any_valid:
            title = f"MuJoCo CAD 数字孪生 · 实测 IMU 驱动 ({self._imu_hz:.1f} Hz)"
            dot = QtGui.QColor(72, 225, 130)
        else:
            title = "MuJoCo CAD 数字孪生 · 实测 IMU 驱动"
            dot = QtGui.QColor(240, 175, 55)

        parts = []
        for idx, name in enumerate(JOINT_NAMES):
            val = self._imu_deg[idx]
            if self._imu_valid[idx] and val is not None:
                parts.append(f"{name}:{val:+5.1f}°")
            else:
                parts.append(f"{name}:  -- ")
        sub = "  ".join(parts) if any_valid else self._imu_status

        fm = QtGui.QFontMetrics(self.font())
        box_w = min(self.width() - 24, max(350, fm.horizontalAdvance(title) + 46,
                                           fm.horizontalAdvance(sub) + 34))
        box = QtCore.QRectF(12, 12, box_w, 52)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 36), 1))
        painter.setBrush(QtGui.QColor(14, 17, 23, 195))
        painter.drawRoundedRect(box, 8, 8)

        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(dot)
        painter.drawEllipse(QtCore.QPointF(26, 27), 5, 5)

        f1 = QtGui.QFont(self.font())
        f1.setBold(True)
        f1.setPointSize(9)
        painter.setFont(f1)
        painter.setPen(QtGui.QColor(238, 242, 248))
        painter.drawText(QtCore.QRectF(38, 16, box_w - 46, 20),
                         QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                         title)

        f2 = QtGui.QFont("Monospace")
        f2.setPointSize(8)
        painter.setFont(f2)
        painter.setPen(QtGui.QColor(185, 210, 235) if any_valid else QtGui.QColor(235, 195, 110))
        painter.drawText(QtCore.QRectF(22, 37, box_w - 30, 20),
                         QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                         sub)

        # Bottom-right interaction hint
        hint = "左键旋转 · 右键平移 · 滚轮缩放 · 双击复位"
        f3 = QtGui.QFont(self.font())
        f3.setPointSize(8)
        painter.setFont(f3)
        painter.setPen(QtGui.QColor(210, 220, 235, 165))
        painter.drawText(
            QtCore.QRectF(12, self.height() - 26, self.width() - 24, 18),
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
            hint,
        )


# ---------------------------------------------------------------- main window

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #101010;
    color: #f2f2f2;
    font-size: 12px;
}
QFrame#TopBar {
    background-color: #161616;
    border-bottom: 1px solid #2f2f2f;
}
QFrame#TopBar QLabel {
    background-color: transparent;
}
QLabel#BrandLogo {
    background-color: #f2f2f2;
    color: #101010;
    font-size: 14px;
    font-weight: 700;
    border-radius: 0px;
}
QLabel#BrandTitle {
    font-size: 14px;
    font-weight: 700;
    color: #f2f2f2;
}
QLabel#BrandSub {
    font-size: 10px;
    color: #757575;
}
QFrame#StatusPill {
    background-color: #101010;
    border: 1px solid #2f2f2f;
    border-radius: 2px;
}
QFrame#StatusPill QLabel {
    background-color: transparent;
}
QFrame#PanelCard {
    background-color: #1a1a1a;
    border: 1px solid #2f2f2f;
    border-radius: 2px;
}
QFrame#PanelCard QLabel {
    background-color: transparent;
    border: none;
}
QFrame#CardHead {
    background-color: #161616;
    border-bottom: 1px solid #262626;
}
QFrame#CardAccent {
    background-color: #f2f2f2;
}
QFrame#KvRow {
    background-color: transparent;
    border-bottom: 1px dashed #262626;
}
QPushButton {
    background-color: #232323;
    border: 1px solid #2f2f2f;
    border-radius: 2px;
    padding: 4px 9px;
    color: #f2f2f2;
}
QPushButton:hover {
    background-color: #2c2c2c;
    border-color: #a8a8a8;
}
QPushButton:pressed {
    background-color: #161616;
}
QPushButton:checked {
    background-color: #f2f2f2;
    border-color: #f2f2f2;
    color: #101010;
    font-weight: 600;
}
QPushButton#TinyBtn {
    padding: 2px 7px;
    font-size: 11px;
}
QPushButton#StopBtn {
    background-color: #2a1717;
    border: 1px solid #6b3434;
    color: #d97a7a;
    font-weight: 600;
}
QPushButton#StopBtn:hover {
    background-color: #3a1f1f;
    border-color: #d97a7a;
}
QLineEdit, QDoubleSpinBox {
    background-color: #161616;
    border: 1px solid #2f2f2f;
    border-radius: 2px;
    padding: 2px 5px;
    color: #f2f2f2;
    font-family: "JetBrains Mono", "Cascadia Code", "Fira Code", monospace;
    font-size: 11px;
}
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #f2f2f2;
}
QComboBox {
    background-color: #232323;
    border: 1px solid #2f2f2f;
    border-radius: 2px;
    padding: 2px 8px;
    color: #f2f2f2;
    font-size: 11px;
}
QComboBox QAbstractItemView {
    background-color: #1a1a1a;
    border: 1px solid #2f2f2f;
    selection-background-color: #f2f2f2;
    selection-color: #101010;
}
QTabWidget::pane {
    border: none;
    background-color: transparent;
}
QTabBar::tab {
    background-color: #161616;
    border: 1px solid #2f2f2f;
    border-radius: 2px;
    padding: 3px 10px;
    margin-right: 4px;
    color: #a8a8a8;
    font-size: 11px;
}
QTabBar::tab:selected {
    background-color: #f2f2f2;
    border-color: #f2f2f2;
    color: #101010;
    font-weight: 600;
}
QCheckBox {
    spacing: 4px;
    color: #a8a8a8;
    font-size: 11px;
    background-color: transparent;
}
QSplitter::handle {
    background-color: #262626;
    width: 3px;
}
QLabel#SectionTitle {
    font-weight: 600;
    color: #f2f2f2;
    font-size: 12px;
}
QLabel#MonoVal {
    font-family: "JetBrains Mono", "Cascadia Code", "Fira Code", monospace;
    font-size: 12px;
    font-weight: 600;
    color: #f2f2f2;
}
QLabel#SubMono {
    font-family: "JetBrains Mono", "Cascadia Code", "Fira Code", monospace;
    font-size: 11px;
    color: #a8a8a8;
}
QLabel#FaintMono {
    font-family: "JetBrains Mono", "Cascadia Code", "Fira Code", monospace;
    font-size: 10px;
    color: #757575;
}
"""


def _load_ui_prefs() -> dict:
    try:
        if CONFIG_PATH.is_file():
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {}


def _save_ui_prefs(prefs: dict) -> None:
    try:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    except OSError:
        pass


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, args: argparse.Namespace):
        super().__init__()
        self._args = args
        self.setWindowTitle("FingerControl 实验台 · MediaPipe 映射 & MuJoCo CAD 数字孪生")
        self.resize(1280, 740)

        prefs = _load_ui_prefs()
        self._rotate_deg = (
            int(args.rotate) % 360
            if args.rotate is not None
            else int(prefs.get("rotate_deg", 0)) % 360
        )
        if args.cad_zero_deg is not None:
            self._cad_zero_deg = [float(v) for v in args.cad_zero_deg]
        elif (isinstance(prefs.get("cad_zero_deg"), list)
              and len(prefs["cad_zero_deg"]) == 4):
            self._cad_zero_deg = [float(v) for v in prefs["cad_zero_deg"]]
        else:
            self._cad_zero_deg = list(DEFAULT_CAD_ZERO_DEG)

        if (isinstance(prefs.get("cad_signs"), list)
                and len(prefs["cad_signs"]) == 4):
            self._cad_signs = [1 if int(s) >= 0 else -1 for s in prefs["cad_signs"]]
        else:
            self._cad_signs = list(DEFAULT_CAD_SIGNS)

        self._scrcpy = ScrcpyManager(
            video_dev=args.source if args.source.startswith("/dev/video") else "/dev/video2",
            camera_id=args.camera_id,
            size=args.camera_size,
            fps=args.camera_fps,
        )

        # IMU rate / freshness tracking
        self._imu_last_recv = 0.0
        self._imu_rate_t0 = time.monotonic()
        self._imu_rate_count = 0
        self._imu_hz = 0.0
        self._imu_conn_text = "等待连接 IMU 估计器..."
        self._imu_diag: dict[str, dict] = {}
        self._drive_source = "imu"  # "imu" | "mediapipe" | "ik_phone" | "ik_pos"
        self._ik_traj_mode = "manual"  # "manual" | "circle" | "figure8"
        self._ik_t0 = time.monotonic()
        self._kin = FingerKinematics(
            mjcf_path=args.mjcf,
            cad_zero_deg=tuple(self._cad_zero_deg),
            cad_signs=tuple(self._cad_signs),
        )
        home_fk = self._kin.fk(DEFAULT_HOME_Q_DEG)
        self._ik_last_q: tuple[float, float, float, float] = DEFAULT_HOME_Q_DEG
        self._ik_home_xyz_m: tuple[float, float, float] = home_fk.tip_pos_m
        self._phone_server = PhoneImuServer(port=args.phone_imu_port)
        self._phone_srv_ok, self._phone_srv_msg = self._phone_server.start()

        self._tracker = PoseTrackingController(stream_hz=15.0)
        self._latest_cam_telemetry: CameraTelemetry | None = None
        self._latest_cmd_telemetry: CameraTelemetry | None = None
        self._cmd_conn_text = "待机"
        self._motor_armed: bool | None = None
        self._motor_fault: bool | None = None
        self._scrcpy_resume_needed = False

        self._build_ui()
        self._bind_shortcuts()
        self._mujoco_view.set_cad_alignment(self._cad_zero_deg, self._cad_signs)
        self._update_ik_tick()

        # Optionally start phone scrcpy stream before camera worker opens /dev/video2
        if args.auto_scrcpy and args.source.startswith("/dev/video"):
            ok, msg = self._scrcpy.start()
            self._btn_scrcpy.setChecked(ok)
            self._video_view.set_status(msg, ok)

        # Start workers (parent=None so QThread destructor never aborts if shutdown is slow)
        self._cam_worker = CameraWorker(
            source=args.source,
            model_path=args.model,
            scene_path=args.scene,
            hand_filter=args.hand,
            rotate_deg=self._rotate_deg,
        )
        self._video_view.finger_clicked.connect(self._cam_worker.request_select_at)
        self._cam_worker.frame_ready.connect(self._on_camera_frame)
        self._cam_worker.status_changed.connect(self._on_camera_status)
        self._cam_worker.start()

        self._imu_worker = ImuWorker(
            mode=args.imu_source,
            ssh_host=args.ssh_host,
            ros_domain_id=args.ros_domain_id,
            rmw=args.rmw,
            state_topic=args.imu_topic,
            diag_topic=args.diag_topic,
        )
        self._imu_worker.state_ready.connect(self._on_imu_state)
        self._imu_worker.diag_ready.connect(self._on_imu_diag)
        self._imu_worker.status_changed.connect(self._on_imu_status)
        self._imu_worker.start()

        self._cmd_worker = PoseCommandWorker(
            mode=args.imu_source,
            ssh_host=args.ssh_host,
            ros_domain_id=args.ros_domain_id,
            rmw=args.rmw,
        )
        self._cmd_worker.reply_ready.connect(self._on_cmd_reply)
        self._cmd_worker.status_changed.connect(self._on_cmd_status)
        self._cmd_worker.start()

        # 30 Hz UI timer for MuJoCo rendering & IMU staleness watchdog
        self._render_timer = QtCore.QTimer(self)
        self._render_timer.setInterval(33)
        self._render_timer.timeout.connect(self._on_render_tick)
        self._render_timer.start()

    @staticmethod
    def _make_card_head(title: str) -> tuple[QtWidgets.QFrame, QtWidgets.QHBoxLayout]:
        head = QtWidgets.QFrame()
        head.setObjectName("CardHead")
        head.setFixedHeight(34)
        lay = QtWidgets.QHBoxLayout(head)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(6)
        bar = QtWidgets.QFrame()
        bar.setObjectName("CardAccent")
        bar.setFixedSize(2, 12)
        lbl = QtWidgets.QLabel(title)
        lbl.setObjectName("SectionTitle")
        lay.addWidget(bar)
        lay.addWidget(lbl)
        return head, lay

    @staticmethod
    def _fixed_mono_label(
        text: str, *, obj_name: str = "SubMono", width: int | None = None,
        align: QtCore.Qt.AlignmentFlag = QtCore.Qt.AlignmentFlag.AlignLeft,
    ) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setObjectName(obj_name)
        lbl.setAlignment(align | QtCore.Qt.AlignmentFlag.AlignVCenter)
        if width is not None:
            lbl.setFixedWidth(width)
            lbl.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Fixed,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
        else:
            lbl.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
        lbl.setFixedHeight(20)
        return lbl

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget(self)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- TopBar (CARTLab flat header) ----
        topbar = QtWidgets.QFrame(self)
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(44)
        tb_lay = QtWidgets.QHBoxLayout(topbar)
        tb_lay.setContentsMargins(12, 6, 12, 6)
        tb_lay.setSpacing(10)

        logo = QtWidgets.QLabel("⟐")
        logo.setObjectName("BrandLogo")
        logo.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        logo.setFixedSize(26, 26)
        tb_lay.addWidget(logo)

        brand_box = QtWidgets.QVBoxLayout()
        brand_box.setContentsMargins(0, 0, 0, 0)
        brand_box.setSpacing(0)
        b_title = QtWidgets.QLabel("FingerControl 实验台")
        b_title.setObjectName("BrandTitle")
        b_sub = QtWidgets.QLabel("五指掌基座 · 四连杆约束 · 纯 IMU CAD 孪生")
        b_sub.setObjectName("BrandSub")
        brand_box.addWidget(b_title)
        brand_box.addWidget(b_sub)
        tb_lay.addLayout(brand_box)

        pill = QtWidgets.QFrame()
        pill.setObjectName("StatusPill")
        pill.setFixedHeight(26)
        pill_lay = QtWidgets.QHBoxLayout(pill)
        pill_lay.setContentsMargins(8, 2, 10, 2)
        pill_lay.setSpacing(6)
        self._pill_dot = QtWidgets.QFrame()
        self._pill_dot.setFixedSize(7, 7)
        self._pill_dot.setStyleSheet("background-color: #d8b26a;")
        self._lbl_top_pill = self._fixed_mono_label("ARM:-- · IMU:--", width=215)
        pill_lay.addWidget(self._pill_dot)
        pill_lay.addWidget(self._lbl_top_pill)
        tb_lay.addWidget(pill)

        tb_lay.addStretch(1)

        self._btn_arm = QtWidgets.QPushButton("使能 ARM")
        self._btn_arm.setObjectName("TinyBtn")
        self._btn_arm.setToolTip("手动发送 /finger/arm true 确认或解除电机使能")
        self._btn_arm.clicked.connect(lambda: self._cmd_worker.send_command({"cmd": "arm", "enabled": True}))
        tb_lay.addWidget(self._btn_arm)

        self._btn_disarm = QtWidgets.QPushButton("卸使能")
        self._btn_disarm.setObjectName("TinyBtn")
        self._btn_disarm.setToolTip("手动发送 /finger/arm false 解除电机使能")
        self._btn_disarm.clicked.connect(lambda: self._cmd_worker.send_command({"cmd": "arm", "enabled": False}))
        tb_lay.addWidget(self._btn_disarm)

        self._combo_drive = QtWidgets.QComboBox()
        self._combo_drive.setFixedWidth(158)
        self._combo_drive.addItem("3D驱动: IMU实测", "imu")
        self._combo_drive.addItem("3D驱动: MediaPipe连杆", "mediapipe")
        self._combo_drive.addItem("3D驱动: IK·手机姿态球", "ik_phone")
        self._combo_drive.addItem("3D驱动: IK·空间目标点", "ik_pos")
        self._combo_drive.setToolTip("切换 MuJoCo 数字孪生驱动源及任务下发来源")
        self._combo_drive.currentIndexChanged.connect(self._on_drive_combo_changed)
        tb_lay.addWidget(self._combo_drive)

        btn_imu_reconn = QtWidgets.QPushButton("重连 IMU")
        btn_imu_reconn.setObjectName("TinyBtn")
        btn_imu_reconn.clicked.connect(lambda: self._imu_worker.request_reconnect())
        tb_lay.addWidget(btn_imu_reconn)

        btn_top_stop = QtWidgets.QPushButton("急停 STOP")
        btn_top_stop.setObjectName("StopBtn")
        btn_top_stop.clicked.connect(self._on_emergency_stop)
        tb_lay.addWidget(btn_top_stop)

        outer.addWidget(topbar)

        # ---- 3-Column Body (Camera | 3D CAD | Fixed Control/Telemetry Rail) ----
        body = QtWidgets.QWidget(self)
        body_lay = QtWidgets.QHBoxLayout(body)
        body_lay.setContentsMargins(10, 10, 10, 10)
        body_lay.setSpacing(10)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, self)

        # Column 1: Phone Camera + MediaPipe Overlay
        cam_card = QtWidgets.QFrame()
        cam_card.setObjectName("PanelCard")
        cam_v = QtWidgets.QVBoxLayout(cam_card)
        cam_v.setContentsMargins(0, 0, 0, 0)
        cam_v.setSpacing(0)
        cam_head, cam_hl = self._make_card_head("手机相机")
        self._btn_rotate = QtWidgets.QPushButton(f"{self._rotate_deg}°")
        self._btn_rotate.setObjectName("TinyBtn")
        self._btn_rotate.setFixedWidth(40)
        self._btn_rotate.setToolTip("顺时针旋转画面 0/90/180/270° (T)")
        self._btn_rotate.clicked.connect(self._cycle_rotate)
        self._chk_mirror = QtWidgets.QCheckBox("镜像")
        self._chk_mirror.toggled.connect(lambda v: self._cam_worker.set_mirror(v))
        btn_reselect = QtWidgets.QPushButton("重选(R)")
        btn_reselect.setObjectName("TinyBtn")
        btn_reselect.clicked.connect(self._reset_selection)
        cam_hl.addStretch(1)
        cam_hl.addWidget(self._btn_rotate)
        cam_hl.addWidget(self._chk_mirror)
        cam_hl.addWidget(btn_reselect)
        cam_v.addWidget(cam_head)
        self._video_view = VideoViewport(self)
        self._video_view.setMinimumSize(320, 320)
        cam_v.addWidget(self._video_view, stretch=1)

        cam_foot = QtWidgets.QFrame()
        cam_foot.setObjectName("CardHead")
        cam_foot.setFixedHeight(30)
        cam_fl = QtWidgets.QHBoxLayout(cam_foot)
        cam_fl.setContentsMargins(8, 3, 8, 3)
        cam_fl.setSpacing(6)
        self._source_edit = QtWidgets.QLineEdit(self._args.source)
        self._source_edit.setFixedWidth(96)
        self._source_edit.returnPressed.connect(self._apply_source)
        btn_apply = QtWidgets.QPushButton("重连")
        btn_apply.setObjectName("TinyBtn")
        btn_apply.clicked.connect(self._apply_source)
        self._btn_scrcpy = QtWidgets.QPushButton("推流")
        self._btn_scrcpy.setObjectName("TinyBtn")
        self._btn_scrcpy.setCheckable(True)
        self._btn_scrcpy.clicked.connect(self._toggle_scrcpy)
        self._chk_skeleton = QtWidgets.QCheckBox("骨骼")
        self._chk_skeleton.setChecked(True)
        self._chk_skeleton.toggled.connect(lambda v: self._cam_worker.set_show_skeleton(v))
        cam_fl.addWidget(self._source_edit)
        cam_fl.addWidget(btn_apply)
        cam_fl.addWidget(self._btn_scrcpy)
        cam_fl.addStretch(1)
        cam_fl.addWidget(self._chk_skeleton)
        cam_v.addWidget(cam_foot)
        splitter.addWidget(cam_card)

        # Column 2: MuJoCo CAD Digital Twin
        cad_card = QtWidgets.QFrame()
        cad_card.setObjectName("PanelCard")
        cad_v = QtWidgets.QVBoxLayout(cad_card)
        cad_v.setContentsMargins(0, 0, 0, 0)
        cad_v.setSpacing(0)
        cad_head, cad_hl = self._make_card_head("3D CAD")
        cad_hl.addStretch(1)
        for key in ("oblique", "side", "front", "top"):
            btn = QtWidgets.QPushButton(str(CAMERA_PRESETS[key]["label"]).split()[0])
            btn.setObjectName("TinyBtn")
            btn.clicked.connect(lambda _chk=False, k=key: self._mujoco_view.apply_preset(k))
            cad_hl.addWidget(btn)
        self._chk_sites = QtWidgets.QCheckBox("IMU")
        self._chk_sites.setChecked(True)
        self._chk_sites.toggled.connect(lambda v: self._mujoco_view.set_visual_options(show_imu_sites=v))
        self._chk_markers = QtWidgets.QCheckBox("标定")
        self._chk_markers.setChecked(False)
        self._chk_markers.toggled.connect(lambda v: self._mujoco_view.set_visual_options(show_markers=v))
        cad_hl.addWidget(self._chk_sites)
        cad_hl.addWidget(self._chk_markers)
        cad_v.addWidget(cad_head)
        self._mujoco_view = MuJoCoViewport(self._args.mjcf, self)
        self._mujoco_view.setMinimumSize(320, 320)
        cad_v.addWidget(self._mujoco_view, stretch=1)
        splitter.addWidget(cad_card)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        body_lay.addWidget(splitter, stretch=1)

        # Column 3: Fixed-Width Zero-Jitter Control & Telemetry Rail (372px)
        rail = QtWidgets.QWidget(self)
        rail.setFixedWidth(372)
        rail.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        rail_lay = QtWidgets.QVBoxLayout(rail)
        rail_lay.setContentsMargins(0, 0, 0, 0)
        rail_lay.setSpacing(10)

        # ---- Card 1: Tabbed Kinematics Mapping (MediaPipe | IK/FK) & Dispatch ----
        mp_card = QtWidgets.QFrame()
        mp_card.setObjectName("PanelCard")
        mp_outer = QtWidgets.QVBoxLayout(mp_card)
        mp_outer.setContentsMargins(0, 0, 0, 0)
        mp_outer.setSpacing(0)
        mp_head, mp_hl = self._make_card_head("运动学映射 & 下发")
        mp_hl.addStretch(1)
        btn_zero = QtWidgets.QPushButton("归零(Z)")
        btn_zero.setObjectName("TinyBtn")
        btn_zero.setToolTip("标定 MediaPipe 当前手姿 / 手机 IMU 当前姿态为零点")
        btn_zero.clicked.connect(self._on_zero_action)
        btn_clear_zero = QtWidgets.QPushButton("清零偏")
        btn_clear_zero.setObjectName("TinyBtn")
        btn_clear_zero.clicked.connect(self._on_clear_zero_action)
        mp_hl.addWidget(btn_zero)
        mp_hl.addWidget(btn_clear_zero)
        mp_outer.addWidget(mp_head)

        mp_body = QtWidgets.QWidget()
        mp_layout = QtWidgets.QVBoxLayout(mp_body)
        mp_layout.setContentsMargins(10, 6, 10, 8)
        mp_layout.setSpacing(6)

        self._ctrl_tabs = QtWidgets.QTabWidget()
        self._ctrl_tabs.currentChanged.connect(self._on_tab_changed)

        # -- Tab 0: MediaPipe 5-Finger Linkage --
        tab_mp = QtWidgets.QWidget()
        tab_mp_lay = QtWidgets.QVBoxLayout(tab_mp)
        tab_mp_lay.setContentsMargins(0, 4, 0, 0)
        tab_mp_lay.setSpacing(5)

        finger_row = QtWidgets.QHBoxLayout()
        finger_row.setSpacing(4)
        for fname, short_cn in (
            ("thumb", "拇指"),
            ("index", "食指"),
            ("middle", "中指"),
            ("ring", "无名指"),
            ("pinky", "小指"),
        ):
            fbtn = QtWidgets.QPushButton(short_cn)
            fbtn.setObjectName("TinyBtn")
            fbtn.clicked.connect(lambda _chk=False, f=fname: self._cam_worker.request_select_finger(f))
            finger_row.addWidget(fbtn, stretch=1)
        tab_mp_lay.addLayout(finger_row)

        self._lbl_mp_status = self._fixed_mono_label("等待视频流...")
        tab_mp_lay.addWidget(self._lbl_mp_status)

        self._mp_val_labels: list[QtWidgets.QLabel] = []
        self._mp_raw_labels: list[QtWidgets.QLabel] = []
        self._mp_lim_labels: list[QtWidgets.QLabel] = []
        raw_names = ("MCP", "ABD", "PIP", "DIP")
        for col, (jdesc, rname) in enumerate(zip(JOINT_DESC, raw_names)):
            row = QtWidgets.QFrame()
            row.setObjectName("KvRow")
            row.setFixedHeight(23)
            rl = QtWidgets.QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(6)
            lbl_name = self._fixed_mono_label(jdesc, obj_name="FaintMono", width=86)
            val = self._fixed_mono_label(
                "  --.-°", obj_name="MonoVal", width=72,
                align=QtCore.Qt.AlignmentFlag.AlignRight,
            )
            lim = self._fixed_mono_label(
                " ", obj_name="FaintMono", width=34,
                align=QtCore.Qt.AlignmentFlag.AlignCenter,
            )
            raw = self._fixed_mono_label(
                f"原{rname}: --.-°", obj_name="SubMono", width=115,
                align=QtCore.Qt.AlignmentFlag.AlignRight,
            )
            rl.addWidget(lbl_name)
            rl.addWidget(val)
            rl.addWidget(lim)
            rl.addStretch(1)
            rl.addWidget(raw)
            tab_mp_lay.addWidget(row)
            self._mp_val_labels.append(val)
            self._mp_lim_labels.append(lim)
            self._mp_raw_labels.append(raw)

        self._ctrl_tabs.addTab(tab_mp, "MediaPipe 五指")

        # -- Tab 1: Dual IK (Phone Orientation Sphere + MuJoCo XYZ) & FK Verification --
        tab_ik = QtWidgets.QWidget()
        tab_ik_lay = QtWidgets.QVBoxLayout(tab_ik)
        tab_ik_lay.setContentsMargins(0, 4, 0, 0)
        tab_ik_lay.setSpacing(5)

        ik_src_row = QtWidgets.QHBoxLayout()
        ik_src_row.setSpacing(4)
        self._btn_ik_phone = QtWidgets.QPushButton("手机姿态球 IK")
        self._btn_ik_phone.setObjectName("TinyBtn")
        self._btn_ik_phone.setCheckable(True)
        self._btn_ik_phone.clicked.connect(lambda: self._set_drive_source("ik_phone"))
        self._btn_ik_pos = QtWidgets.QPushButton("空间位置 IK")
        self._btn_ik_pos.setObjectName("TinyBtn")
        self._btn_ik_pos.setCheckable(True)
        self._btn_ik_pos.clicked.connect(lambda: self._set_drive_source("ik_pos"))
        btn_adb_phone = QtWidgets.QPushButton("连接手机(ADB)")
        btn_adb_phone.setObjectName("TinyBtn")
        btn_adb_phone.setToolTip("执行 adb reverse 并在手机打开 IMU 遥操作网页")
        btn_adb_phone.clicked.connect(self._on_connect_phone_imu)
        ik_src_row.addWidget(self._btn_ik_phone)
        ik_src_row.addWidget(self._btn_ik_pos)
        ik_src_row.addWidget(btn_adb_phone)
        tab_ik_lay.addLayout(ik_src_row)

        traj_row = QtWidgets.QHBoxLayout()
        traj_row.setSpacing(4)
        self._ik_traj_btns: dict[str, QtWidgets.QPushButton] = {}
        for pat, pat_label in (("manual", "手动XYZ"), ("circle", "画圆轨迹"), ("figure8", "8字轨迹")):
            pbtn = QtWidgets.QPushButton(pat_label)
            pbtn.setObjectName("TinyBtn")
            pbtn.setCheckable(True)
            pbtn.setChecked(pat == "manual")
            pbtn.clicked.connect(lambda _c=False, p=pat: self._set_ik_traj(p))
            traj_row.addWidget(pbtn, stretch=1)
            self._ik_traj_btns[pat] = pbtn
        btn_ik_home = QtWidgets.QPushButton("回Home")
        btn_ik_home.setObjectName("TinyBtn")
        btn_ik_home.clicked.connect(self._reset_ik_home)
        traj_row.addWidget(btn_ik_home)
        tab_ik_lay.addLayout(traj_row)

        xyz_row = QtWidgets.QHBoxLayout()
        xyz_row.setSpacing(5)
        self._ik_xyz_spins: list[QtWidgets.QDoubleSpinBox] = []
        xyz_ranges = ((-90.0, 90.0), (-20.0, 165.0), (25.0, 215.0))
        for axis_name, (lo_mm, hi_mm), init_m in zip(("X", "Y", "Z"), xyz_ranges, self._ik_home_xyz_m):
            lbl_ax = self._fixed_mono_label(axis_name, obj_name="FaintMono", width=12)
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(lo_mm, hi_mm)
            sp.setSingleStep(2.0)
            sp.setDecimals(1)
            sp.setSuffix("mm")
            sp.setFixedHeight(22)
            sp.setValue(init_m * 1000.0)
            sp.valueChanged.connect(self._on_ik_xyz_edited)
            xyz_row.addWidget(lbl_ax)
            xyz_row.addWidget(sp, stretch=1)
            self._ik_xyz_spins.append(sp)
        tab_ik_lay.addLayout(xyz_row)

        self._lbl_ik_status = self._fixed_mono_label(self._phone_srv_msg)
        tab_ik_lay.addWidget(self._lbl_ik_status)

        self._lbl_ik_tgt = self._fixed_mono_label("目标 Xd:--  Yd:--  Zd:-- mm", obj_name="SubMono")
        self._lbl_ik_fk = self._fixed_mono_label("FK  Xf:--  Yf:--  Zf:-- mm", obj_name="MonoVal")
        self._lbl_ik_err = self._fixed_mono_label("误差: --.- mm · 迭代:-- · κ:--", obj_name="FaintMono")
        self._lbl_ik_q = self._fixed_mono_label("IK J1..J4: (--.-, --.-, --.-, --.-)°", obj_name="SubMono")
        for kv_lbl in (self._lbl_ik_tgt, self._lbl_ik_fk, self._lbl_ik_err, self._lbl_ik_q):
            row_f = QtWidgets.QFrame()
            row_f.setObjectName("KvRow")
            row_f.setFixedHeight(21)
            rl = QtWidgets.QHBoxLayout(row_f)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.addWidget(kv_lbl)
            tab_ik_lay.addWidget(row_f)

        self._ctrl_tabs.addTab(tab_ik, "IK 逆解 · FK 验证")
        mp_layout.addWidget(self._ctrl_tabs)

        cmd_grid = QtWidgets.QGridLayout()
        cmd_grid.setSpacing(6)
        self._btn_mode_idle = QtWidgets.QPushButton("仅预览 (暂停)")
        self._btn_mode_idle.setCheckable(True)
        self._btn_mode_idle.setChecked(True)
        self._btn_mode_idle.setFixedHeight(28)
        self._btn_mode_idle.clicked.connect(self._set_idle_mode)

        self._btn_mode_single = QtWidgets.QPushButton("单次捕获发送 (Space)")
        self._btn_mode_single.setCheckable(True)
        self._btn_mode_single.setFixedHeight(28)
        self._btn_mode_single.clicked.connect(self._on_single_capture)

        self._btn_mode_cont = QtWidgets.QPushButton("持续追踪 (15Hz)")
        self._btn_mode_cont.setCheckable(True)
        self._btn_mode_cont.setFixedHeight(28)
        self._btn_mode_cont.clicked.connect(self._toggle_continuous_mode)

        self._btn_cmd_stop = QtWidgets.QPushButton("急停 STOP")
        self._btn_cmd_stop.setObjectName("StopBtn")
        self._btn_cmd_stop.setFixedHeight(28)
        self._btn_cmd_stop.clicked.connect(self._on_emergency_stop)

        cmd_grid.addWidget(self._btn_mode_idle, 0, 0)
        cmd_grid.addWidget(self._btn_mode_single, 0, 1)
        cmd_grid.addWidget(self._btn_mode_cont, 1, 0)
        cmd_grid.addWidget(self._btn_cmd_stop, 1, 1)
        mp_layout.addLayout(cmd_grid)

        self._lbl_cmd_status = self._fixed_mono_label("仅预览 · 待命")
        self._lbl_ctrl_fb = self._fixed_mono_label("控制器: 待命", obj_name="FaintMono")
        mp_layout.addWidget(self._lbl_cmd_status)
        mp_layout.addWidget(self._lbl_ctrl_fb)
        mp_outer.addWidget(mp_body)
        rail_lay.addWidget(mp_card)

        # ---- Card 2: IMU Estimator & CAD Mechanical Zero Alignment ----
        imu_card = QtWidgets.QFrame()
        imu_card.setObjectName("PanelCard")
        imu_outer = QtWidgets.QVBoxLayout(imu_card)
        imu_outer.setContentsMargins(0, 0, 0, 0)
        imu_outer.setSpacing(0)
        imu_head, imu_hl = self._make_card_head("IMU 实测 & CAD 零位")
        imu_hl.addStretch(1)
        btn_preset_straight = QtWidgets.QPushButton("J4+62°")
        btn_preset_straight.setObjectName("TinyBtn")
        btn_preset_straight.clicked.connect(lambda: self._apply_cad_preset(DEFAULT_CAD_ZERO_DEG))
        btn_preset_zero = QtWidgets.QPushButton("0°")
        btn_preset_zero.setObjectName("TinyBtn")
        btn_preset_zero.clicked.connect(lambda: self._apply_cad_preset((0.0, 0.0, 0.0, 0.0)))
        imu_hl.addWidget(btn_preset_straight)
        imu_hl.addWidget(btn_preset_zero)
        imu_outer.addWidget(imu_head)

        imu_body = QtWidgets.QWidget()
        imu_layout = QtWidgets.QVBoxLayout(imu_body)
        imu_layout.setContentsMargins(10, 8, 10, 10)
        imu_layout.setSpacing(6)

        self._lbl_imu_status = self._fixed_mono_label("等待 SSH 连接...")
        imu_layout.addWidget(self._lbl_imu_status)

        self._imu_val_labels: list[QtWidgets.QLabel] = []
        self._imu_sub_labels: list[QtWidgets.QLabel] = []
        self._cad_offset_spins: list[QtWidgets.QDoubleSpinBox] = []
        self._cad_sign_btns: list[QtWidgets.QPushButton] = []
        for col, name in enumerate(JOINT_NAMES):
            row = QtWidgets.QFrame()
            row.setObjectName("KvRow")
            row.setFixedHeight(28)
            rl = QtWidgets.QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(6)

            lbl_j = self._fixed_mono_label(name, obj_name="FaintMono", width=22)
            val = self._fixed_mono_label(
                "  --.-°", obj_name="MonoVal", width=66,
                align=QtCore.Qt.AlignmentFlag.AlignRight,
            )
            sub = self._fixed_mono_label(
                " --.-°/s", obj_name="FaintMono", width=98,
                align=QtCore.Qt.AlignmentFlag.AlignRight,
            )

            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-180.0, 180.0)
            spin.setSingleStep(1.0)
            spin.setDecimals(1)
            spin.setSuffix("°")
            spin.setFixedSize(68, 22)
            spin.setToolTip("CAD零位相对实机机械零位的偏置角")
            spin.setValue(self._cad_zero_deg[col])
            spin.valueChanged.connect(self._on_cad_alignment_changed)

            sign_btn = QtWidgets.QPushButton("-q" if self._cad_signs[col] < 0 else "+q")
            sign_btn.setObjectName("TinyBtn")
            sign_btn.setFixedSize(32, 22)
            sign_btn.setToolTip("切换 CAD 旋转方向 (-q / +q)")
            sign_btn.clicked.connect(lambda _chk=False, i=col: self._toggle_cad_sign(i))

            rl.addWidget(lbl_j)
            rl.addWidget(val)
            rl.addWidget(sub)
            rl.addStretch(1)
            rl.addWidget(spin)
            rl.addWidget(sign_btn)
            imu_layout.addWidget(row)

            self._imu_val_labels.append(val)
            self._imu_sub_labels.append(sub)
            self._cad_offset_spins.append(spin)
            self._cad_sign_btns.append(sign_btn)

        imu_outer.addWidget(imu_body)
        rail_lay.addWidget(imu_card)
        rail_lay.addStretch(1)

        body_lay.addWidget(rail, stretch=0)
        outer.addWidget(body, stretch=1)
        self.setCentralWidget(central)

    def _bind_shortcuts(self) -> None:
        QtGui.QShortcut(QtGui.QKeySequence("R"), self, self._reset_selection)
        QtGui.QShortcut(QtGui.QKeySequence("T"), self, self._cycle_rotate)
        QtGui.QShortcut(QtGui.QKeySequence("Z"), self, self._on_zero_action)
        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, self._on_single_capture)
        QtGui.QShortcut(QtGui.QKeySequence("Q"), self, self.close)
        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self, self.close)
        QtGui.QShortcut(QtGui.QKeySequence("1"), self, lambda: self._mujoco_view.apply_preset("oblique"))
        QtGui.QShortcut(QtGui.QKeySequence("2"), self, lambda: self._mujoco_view.apply_preset("side"))
        QtGui.QShortcut(QtGui.QKeySequence("3"), self, lambda: self._mujoco_view.apply_preset("front"))
        QtGui.QShortcut(QtGui.QKeySequence("4"), self, lambda: self._mujoco_view.apply_preset("top"))

    # ---- actions ----

    def _save_prefs(self) -> None:
        _save_ui_prefs({
            "rotate_deg": self._rotate_deg,
            "cad_zero_deg": self._cad_zero_deg,
            "cad_signs": self._cad_signs,
        })

    def _cycle_rotate(self) -> None:
        self._rotate_deg = (self._rotate_deg + 90) % 360
        self._btn_rotate.setText(f"{self._rotate_deg}°")
        self._cam_worker.set_rotate_deg(self._rotate_deg)
        self._save_prefs()

    def _apply_cad_preset(self, offsets: tuple[float, ...]) -> None:
        for spin, val in zip(self._cad_offset_spins, offsets):
            spin.blockSignals(True)
            spin.setValue(float(val))
            spin.blockSignals(False)
        self._on_cad_alignment_changed()

    def _toggle_cad_sign(self, idx: int) -> None:
        self._cad_signs[idx] = 1 if self._cad_signs[idx] < 0 else -1
        self._cad_sign_btns[idx].setText("-q" if self._cad_signs[idx] < 0 else "+q")
        self._on_cad_alignment_changed()

    def _on_cad_alignment_changed(self) -> None:
        self._cad_zero_deg = [float(s.value()) for s in self._cad_offset_spins]
        self._mujoco_view.set_cad_alignment(self._cad_zero_deg, self._cad_signs)
        self._kin.set_alignment(tuple(self._cad_zero_deg), tuple(self._cad_signs))
        self._ik_home_xyz_m = self._kin.fk(DEFAULT_HOME_Q_DEG).tip_pos_m
        self._save_prefs()

    def _apply_source(self) -> None:
        src = self._source_edit.text().strip()
        if src:
            self._cam_worker.set_source(src)

    def _toggle_scrcpy(self, checked: bool) -> None:
        if checked:
            src = self._source_edit.text().strip()
            if src.startswith("/dev/video"):
                self._scrcpy.video_dev = src
            ok, msg = self._scrcpy.start()
            self._btn_scrcpy.setChecked(ok)
            self._video_view.set_status(msg, ok)
            if ok:
                self._cam_worker.set_source(self._scrcpy.video_dev)
        else:
            self._scrcpy.stop()
            self._video_view.set_status("已停止手机推流", False)

    def _reset_selection(self) -> None:
        self._cam_worker.request_reset_selection()

    def _on_zero_action(self) -> None:
        if self._drive_source == "ik_phone" or self._ctrl_tabs.currentIndex() == 1:
            if self._phone_server.tracker.calibrate_zero():
                self._ik_last_q = DEFAULT_HOME_Q_DEG
                self._update_ik_tick()
                self._lbl_ik_status.setText("手机 IMU 已归零 -> 直立零位 (0,0,0,0)°")
            else:
                self._cam_worker.request_calibrate_zero()
        else:
            self._cam_worker.request_calibrate_zero()

    def _on_clear_zero_action(self) -> None:
        if self._drive_source == "ik_phone" or self._ctrl_tabs.currentIndex() == 1:
            self._phone_server.tracker.clear_zero()
            self._lbl_ik_status.setText("已清除手机 IMU 零偏")
        self._cam_worker.request_clear_zero()

    def _on_connect_phone_imu(self) -> None:
        ok, msg = setup_adb_phone_bridge(port=self._phone_server.port, open_browser=True)
        self._lbl_ik_status.setText(msg if ok else msg)
        if ok:
            self._set_drive_source("ik_phone")

    def _set_ik_traj(self, pattern: str) -> None:
        self._ik_traj_mode = pattern
        for pat, btn in self._ik_traj_btns.items():
            btn.setChecked(pat == pattern)
        for sp in self._ik_xyz_spins:
            sp.setReadOnly(pattern != "manual" or self._drive_source == "ik_phone")
        if pattern != "manual":
            self._ik_t0 = time.monotonic()
            self._set_drive_source("ik_pos")

    def _on_ik_xyz_edited(self) -> None:
        if self._drive_source not in ("ik_pos", "ik_phone"):
            self._set_drive_source("ik_pos")
        self._update_ik_tick()

    def _reset_ik_home(self) -> None:
        self._set_ik_traj("manual")
        self._ik_home_xyz_m = self._kin.fk(DEFAULT_HOME_Q_DEG).tip_pos_m
        self._ik_last_q = DEFAULT_HOME_Q_DEG
        for sp, m_val in zip(self._ik_xyz_spins, self._ik_home_xyz_m):
            sp.blockSignals(True)
            sp.setValue(m_val * 1000.0)
            sp.blockSignals(False)
        self._update_ik_tick()

    def _on_tab_changed(self, index: int) -> None:
        if index == 1 and self._drive_source not in ("ik_phone", "ik_pos"):
            self._set_drive_source("ik_pos")
        elif index == 0 and self._drive_source in ("ik_phone", "ik_pos"):
            self._set_drive_source("mediapipe")

    def _on_drive_combo_changed(self, idx: int) -> None:
        mode = self._combo_drive.itemData(idx)
        if mode:
            self._set_drive_source(str(mode))

    def _set_drive_source(self, source: str) -> None:
        if source not in ("imu", "mediapipe", "ik_phone", "ik_pos"):
            return
        self._drive_source = source
        idx = self._combo_drive.findData(source)
        if idx >= 0 and self._combo_drive.currentIndex() != idx:
            self._combo_drive.blockSignals(True)
            self._combo_drive.setCurrentIndex(idx)
            self._combo_drive.blockSignals(False)
        self._btn_ik_phone.setChecked(source == "ik_phone")
        self._btn_ik_pos.setChecked(source == "ik_pos")
        want_tab = 1 if source in ("ik_phone", "ik_pos") else 0
        if self._ctrl_tabs.currentIndex() != want_tab:
            self._ctrl_tabs.blockSignals(True)
            self._ctrl_tabs.setCurrentIndex(want_tab)
            self._ctrl_tabs.blockSignals(False)
        for sp in self._ik_xyz_spins:
            sp.setReadOnly(source == "ik_phone" or self._ik_traj_mode != "manual")

        if source in ("ik_phone", "ik_pos"):
            self._cam_worker.set_paused(True)
            if self._btn_scrcpy.isChecked() or self._scrcpy._proc is not None:
                self._scrcpy.stop()
                self._btn_scrcpy.setChecked(False)
                self._scrcpy_resume_needed = True
            self._video_view.set_status(
                "IK 模式运行中 · 已关闭手机相机推流以释放 USB 带宽", False, clear_pixmap=True
            )
            self._update_ik_tick()
        else:
            self._mujoco_view.set_ik_markers(None, None)
            self._cam_worker.set_paused(False)
            if self._scrcpy_resume_needed:
                self._scrcpy_resume_needed = False
                self._toggle_scrcpy(True)

    def _active_dispatch_telemetry(self) -> CameraTelemetry | None:
        if self._drive_source in ("ik_phone", "ik_pos"):
            return self._latest_cmd_telemetry
        return self._latest_cam_telemetry

    def _sync_track_buttons(self) -> None:
        mode = self._tracker.mode
        self._btn_mode_idle.setChecked(mode == "idle")
        self._btn_mode_single.setChecked(mode == "single")
        self._btn_mode_cont.setChecked(mode == "continuous")

    def _dispatch_cmds(self, cmds: list[dict]) -> None:
        for cmd in cmds:
            self._cmd_worker.send_command(cmd)

    def _set_idle_mode(self) -> None:
        cmds = self._tracker.set_mode("idle")
        self._dispatch_cmds(cmds)
        self._sync_track_buttons()
        self._lbl_cmd_status.setText(f"仅预览 · {self._cmd_conn_text}")

    def _on_single_capture(self) -> None:
        tel = self._active_dispatch_telemetry()
        cmds, status_text, _vals = self._tracker.trigger_single(tel)
        self._dispatch_cmds(cmds)
        self._sync_track_buttons()
        self._lbl_cmd_status.setText(status_text)

    def _toggle_continuous_mode(self, checked: bool) -> None:
        if checked:
            cmds = self._tracker.set_mode("continuous")
            self._dispatch_cmds(cmds)
            self._sync_track_buttons()
            tel = self._active_dispatch_telemetry()
            if tel is not None and tel.selection_state == "locked" and tel.target_deg is not None:
                self._lbl_cmd_status.setText("持续追踪已开启 · 正在连续下发")
            else:
                self._lbl_cmd_status.setText("持续追踪待命中 · 请先选定目标姿态")
        else:
            self._set_idle_mode()

    def _update_ik_tick(self) -> None:
        now = time.monotonic()
        src = self._drive_source
        if src == "ik_phone":
            sample = self._phone_server.tracker.latest()
            if sample is not None and (now - sample.stamp_s) < 1.5:
                tgt = phone_spherical_target(
                    self._kin, sample.pitch_deg, sample.yaw_deg, sample.roll_deg
                )
                self._lbl_ik_status.setText(
                    f"手机IMU {sample.hz:3.0f}Hz · P:{sample.pitch_deg:+4.0f}° Y:{sample.yaw_deg:+4.0f}° R:{sample.roll_deg:+4.0f}°"
                )
            else:
                tgt = self._ik_home_xyz_m
                self._lbl_ik_status.setText(
                    f"{self._phone_srv_msg} · 等待手机数据 (http://localhost:{self._phone_server.port})"
                )
            for sp, m_val in zip(self._ik_xyz_spins, tgt):
                sp.blockSignals(True)
                sp.setValue(m_val * 1000.0)
                sp.blockSignals(False)
        else:
            if self._ik_traj_mode in ("circle", "figure8"):
                tgt = workspace_trajectory_target(
                    self._kin, self._ik_traj_mode, now - self._ik_t0
                )
                for sp, m_val in zip(self._ik_xyz_spins, tgt):
                    sp.blockSignals(True)
                    sp.setValue(m_val * 1000.0)
                    sp.blockSignals(False)
                self._lbl_ik_status.setText(f"空间轨迹 IK · {self._ik_traj_mode}")
            else:
                tgt = tuple(sp.value() / 1000.0 for sp in self._ik_xyz_spins)
                self._lbl_ik_status.setText("空间目标位置 IK (手动 XYZ)")

        ik = self._kin.solve_ik(tgt, q_init_deg=self._ik_last_q)
        self._ik_last_q = ik.q_deg
        xd, yd, zd = (v * 1000.0 for v in ik.target_pos_m)
        xf, yf, zf = (v * 1000.0 for v in ik.fk.tip_pos_m)
        self._lbl_ik_tgt.setText(f"目标 Xd:{xd:+5.1f} Yd:{yd:+5.1f} Zd:{zd:+5.1f}mm")
        self._lbl_ik_fk.setText(f"FK  Xf:{xf:+5.1f} Yf:{yf:+5.1f} Zf:{zf:+5.1f}mm")
        self._lbl_ik_err.setText(
            f"误差:{ik.error_m * 1000.0:4.2f}mm · k={ik.iterations:2d} · κ={ik.fk.jacobian_cond:4.1f}"
        )
        q1, q2, q3, q4 = ik.q_deg
        self._lbl_ik_q.setText(f"IK J: ({q1:+5.1f},{q2:+5.1f},{q3:+5.1f},{q4:+5.1f})°")

        ik_tel = CameraTelemetry(
            fps=30.0, width=0, height=0, hand_count=1,
            selection_state="locked", handedness="IK",
            finger=("phone_sphere" if src == "ik_phone" else "target_xyz"),
            cycles=0, target_deg=ik.q_deg, preview_deg=ik.q_deg,
            raw_angles_deg=ik.q_deg, source_label=src, palm_ok=True,
        )
        self._latest_cmd_telemetry = ik_tel

        if src in ("ik_phone", "ik_pos"):
            self._mujoco_view.set_ik_markers(ik.target_pos_m, ik.fk.tip_pos_m)
            self._mujoco_view.set_imu_pose(
                [math.radians(v) for v in ik.q_deg],
                [True, True, True, True],
                is_live=True,
                hz=30.0,
                status_text=f"{'手机球面' if src == 'ik_phone' else '空间目标'} IK (err={ik.error_m * 1000.0:.2f}mm)",
            )
            stream_cmd = self._tracker.on_telemetry(ik_tel, now)
            if stream_cmd is not None:
                self._cmd_worker.send_command(stream_cmd)
                if stream_cmd.get("cmd") == "stream":
                    d = stream_cmd["deg"]
                    self._lbl_cmd_status.setText(
                        f"IK持续 -> [{d[0]:+.1f},{d[1]:+.1f},{d[2]:+.1f},{d[3]:+.1f}]°"
                    )

    def _on_emergency_stop(self) -> None:
        cmds = self._tracker.emergency_stop()
        self._dispatch_cmds(cmds)
        self._sync_track_buttons()
        self._lbl_cmd_status.setText("已发送急停 /finger/pose/stop · 退回仅预览")

    # ---- slots ----

    @QtCore.Slot(QtGui.QImage, object)
    def _on_camera_frame(self, image: QtGui.QImage, tel: CameraTelemetry) -> None:
        if self._drive_source in ("ik_phone", "ik_pos"):
            return
        self._latest_cam_telemetry = tel
        self._video_view.set_frame(image, tel)
        palm_tag = "5F基座OK" if tel.palm_ok else "需五指入镜"
        zero_tag = " · 已归零" if tel.zero_calibrated else ""
        if tel.selection_state == "locked" and tel.target_deg is not None:
            mode_tag = (
                f"已锁定 {tel.handedness} {tel.finger} · {palm_tag}{zero_tag} · {tel.fps:.1f} FPS"
            )
            vals = tel.target_deg
            val_style = "color: #5cf09d;"
        elif tel.preview_deg is not None:
            mode_tag = (
                f"未选指(预览 {tel.finger or 'index'} · {palm_tag}{zero_tag}) · 手:{tel.hand_count} · {tel.fps:.1f} FPS"
            )
            vals = tel.preview_deg
            val_style = "color: #7cc9ff;"
        else:
            mode_tag = (
                f"请点击叠加层手指 · {palm_tag}{zero_tag} · 手:{tel.hand_count} · {tel.fps:.1f} FPS"
            )
            vals = None
            val_style = "color: #93a4bc;"
        self._lbl_mp_status.setText(mode_tag)

        raw_names = ("MCP", "ABD", "PIP", "DIP")
        for idx in range(4):
            if vals is not None:
                self._mp_val_labels[idx].setText(f"{vals[idx]:+6.1f}°")
                self._mp_val_labels[idx].setStyleSheet(
                    "color: #d8b26a;" if tel.clamped_axes[idx] else val_style
                )
            else:
                self._mp_val_labels[idx].setText("  --.-°")
                self._mp_val_labels[idx].setStyleSheet("color: #757575;")
            self._mp_lim_labels[idx].setText("限位" if tel.clamped_axes[idx] else "")
            self._mp_lim_labels[idx].setStyleSheet(
                "color: #d8b26a;" if tel.clamped_axes[idx] else "color: #757575;"
            )
            if tel.raw_angles_deg is not None:
                self._mp_raw_labels[idx].setText(
                    f"原{raw_names[idx]}:{tel.raw_angles_deg[idx]:+6.1f}°"
                )
            else:
                self._mp_raw_labels[idx].setText(f"原{raw_names[idx]}:  --.-°")

        if self._drive_source == "mediapipe" and vals is not None:
            self._mujoco_view.set_imu_pose(
                [math.radians(v) for v in vals],
                [True, True, True, True],
                is_live=True,
                hz=tel.fps,
                status_text=f"MediaPipe 四连杆预览 ({tel.handedness or ''} {tel.finger or 'index'})",
            )

        if self._drive_source not in ("ik_phone", "ik_pos"):
            stream_cmd = self._tracker.on_telemetry(tel, time.monotonic())
            if stream_cmd is not None:
                self._cmd_worker.send_command(stream_cmd)
                if stream_cmd.get("cmd") == "stream":
                    d = stream_cmd["deg"]
                    self._lbl_cmd_status.setText(
                        f"持续下发 -> [{d[0]:+.1f}, {d[1]:+.1f}, {d[2]:+.1f}, {d[3]:+.1f}]°"
                    )
                elif stream_cmd.get("cmd") == "release":
                    self._lbl_cmd_status.setText("持续追踪: 目标丢失，已释放停止")

    @QtCore.Slot(str, bool)
    def _on_camera_status(self, message: str, ok: bool) -> None:
        self._video_view.set_status(message, ok)
        if not ok:
            self._lbl_mp_status.setText(message)

    def _refresh_top_pill(self) -> None:
        arm_str = (
            "FAULT"
            if self._motor_fault
            else ("已使能" if self._motor_armed else ("待命" if self._motor_armed is False else "--"))
        )
        imu_str = f"{self._imu_hz:4.1f}Hz" if self._imu_last_recv > 0 else "离线"
        self._lbl_top_pill.setText(f"ARM:{arm_str} | IMU:{imu_str}")
        if self._motor_fault:
            dot = "#d97a7a"
        elif self._motor_armed:
            dot = "#8fbf7f"
        elif self._imu_last_recv > 0:
            dot = "#d8b26a"
        else:
            dot = "#757575"
        self._pill_dot.setStyleSheet(f"background-color: {dot};")

    @QtCore.Slot(dict)
    def _on_imu_state(self, msg: dict) -> None:
        now = time.monotonic()
        self._imu_last_recv = now
        self._imu_rate_count += 1
        if now - self._imu_rate_t0 >= 0.5:
            self._imu_hz = self._imu_rate_count / (now - self._imu_rate_t0)
            self._imu_rate_t0 = now
            self._imu_rate_count = 0

        pos_rad = msg.get("position_rad", [None, None, None, None])
        vel_rad = msg.get("velocity_rad_s", [None, None, None, None])
        valid = msg.get("valid", [False, False, False, False])
        any_valid = any(valid)
        status = (
            f"实测在线 ({self._imu_hz:4.1f} Hz · bench_fwd)"
            if any_valid
            else "IMU 初始化校准中..."
        )
        self._lbl_imu_status.setText(status)
        self._refresh_top_pill()
        if self._drive_source == "imu":
            self._mujoco_view.set_imu_pose(
                pos_rad, valid, is_live=True, hz=self._imu_hz, status_text=status
            )

        for idx, name in enumerate(JOINT_NAMES):
            p = pos_rad[idx] if idx < len(pos_rad) else None
            v = vel_rad[idx] if idx < len(vel_rad) else None
            ok = bool(valid[idx]) if idx < len(valid) else False
            diag = self._imu_diag.get(name, {})
            lvl = diag.get("level")
            lvl_tag = {0: "OK", 1: "W", 2: "E", 3: "-"}.get(lvl, "OK" if ok else "--")
            if ok and p is not None:
                self._imu_val_labels[idx].setText(f"{math.degrees(p):+6.1f}°")
                color = "#8fbf7f" if lvl in (None, 0) else "#d8b26a"
                self._imu_val_labels[idx].setStyleSheet(f"color: {color};")
            else:
                self._imu_val_labels[idx].setText("  --.-°")
                self._imu_val_labels[idx].setStyleSheet("color: #757575;")
            vel_txt = f"{math.degrees(v):+6.1f}°/s" if v is not None else "  --.-°/s"
            self._imu_sub_labels[idx].setText(f"{vel_txt} · {lvl_tag}")

    @QtCore.Slot(str, bool)
    def _on_cmd_status(self, message: str, _ok: bool) -> None:
        self._cmd_conn_text = message
        if self._tracker.mode == "idle":
            self._lbl_cmd_status.setText(f"仅预览 · {message}")

    @QtCore.Slot(dict)
    def _on_cmd_reply(self, msg: dict) -> None:
        mtype = msg.get("type")
        if mtype == "cmd_err":
            self._lbl_ctrl_fb.setText(f"指令错误: {msg.get('error', '')}")
            self._lbl_ctrl_fb.setStyleSheet("color: #d97a7a;")
        elif mtype == "motor_flags":
            self._motor_armed = msg.get("armed")
            self._motor_fault = msg.get("fault")
            self._refresh_top_pill()
        elif mtype == "pose_status":
            try:
                payload = json.loads(str(msg.get("raw", "")))
                state = payload.get("state", "")
                detail = payload.get("message", "")
                self._lbl_ctrl_fb.setText(f"控制器[{state}]: {detail}")
                if state in ("rejected", "interrupted", "timed_out"):
                    self._lbl_ctrl_fb.setStyleSheet("color: #d97a7a;")
                elif state in ("arming", "running", "accepted"):
                    self._lbl_ctrl_fb.setStyleSheet("color: #d8b26a;")
                else:
                    self._lbl_ctrl_fb.setStyleSheet("color: #8fbf7f;")
            except (json.JSONDecodeError, AttributeError):
                pass

    @QtCore.Slot(dict)
    def _on_imu_diag(self, msg: dict) -> None:
        joints = msg.get("joints")
        if isinstance(joints, dict):
            self._imu_diag = joints

    @QtCore.Slot(str, bool)
    def _on_imu_status(self, message: str, ok: bool) -> None:
        self._imu_conn_text = message
        self._lbl_imu_status.setText(message)
        if self._drive_source == "imu" and (not ok or self._imu_last_recv == 0.0):
            self._mujoco_view.set_imu_status(message, is_live=False)

    def _on_render_tick(self) -> None:
        if self._imu_last_recv > 0 and (time.monotonic() - self._imu_last_recv) > 0.8:
            stale_msg = f"IMU 数据超时 (>0.8s) · {self._imu_conn_text}"
            self._lbl_imu_status.setText(stale_msg)
            if self._drive_source == "imu":
                self._mujoco_view.set_imu_status(stale_msg, is_live=False)
            self._imu_last_recv = 0.0
            self._refresh_top_pill()
        if self._drive_source in ("ik_phone", "ik_pos"):
            self._update_ik_tick()
        self._mujoco_view.tick_render()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self._render_timer.stop()
        self._dispatch_cmds(self._tracker.set_mode("idle"))
        self._phone_server.stop()
        self._cam_worker.stop()
        self._imu_worker.stop()
        self._cmd_worker.stop()
        # Stop scrcpy first so a blocking capture.read() on /dev/video2 unblocks promptly.
        self._scrcpy.stop()
        self._cam_worker.wait(5000)
        self._imu_worker.wait(5000)
        self._cmd_worker.wait(5000)
        self._mujoco_view.close_renderer()
        super().closeEvent(event)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="OpenCV video source: /dev/video2, camera index 0, video path, or stream URL")
    parser.add_argument("--auto-scrcpy", action="store_true",
                        help="Automatically start scrcpy --v4l2-sink when --source is /dev/video*")
    parser.add_argument("--camera-id", default="0", help="Android phone camera ID for scrcpy (default: 0 rear)")
    parser.add_argument("--camera-size", default="1280x720", help="Phone camera resolution for scrcpy")
    parser.add_argument("--camera-fps", type=int, default=30, help="Phone camera FPS for scrcpy")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MediaPipe hand_landmarker.task path")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF, help="MuJoCo CAD finger.xml path")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE, help="Scene config JSON path")
    parser.add_argument("--hand", choices=("Left", "Right"), default=None, help="Optional hand-side filter")
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=None,
                        help="Initial clockwise rotation of phone video in degrees (0, 90, 180, 270)")
    parser.add_argument("--cad-zero-deg", type=float, nargs=4, metavar=("J1", "J2", "J3", "J4"), default=None,
                        help="CAD joint offsets in degrees corresponding to real mechanical zero (default: 0 0 0 62)")
    parser.add_argument("--imu-source", choices=("ssh", "ros", "mock"), default="ssh",
                        help="IMU data source: ssh (default, finger-ros container via SSH), ros (local), or mock")
    parser.add_argument("--ssh-host", default="finger-ros", help="SSH host alias for ROS container (default: finger-ros)")
    parser.add_argument("--ros-domain-id", type=int, default=42, help="ROS_DOMAIN_ID (default: 42)")
    parser.add_argument("--rmw", default="rmw_fastrtps_cpp", help="RMW_IMPLEMENTATION (default: rmw_fastrtps_cpp)")
    parser.add_argument("--imu-topic", default="/finger/imu_chain/state", help="ROS 2 JointState topic from IMU estimator")
    parser.add_argument("--diag-topic", default="/finger/imu_chain/diagnostics", help="ROS 2 DiagnosticArray topic")
    parser.add_argument("--phone-imu-port", type=int, default=8765,
                        help="Local HTTP/WebSocket port for phone IMU orientation (0 for ephemeral)")
    parser.add_argument("--snapshot-out", type=Path, default=None,
                        help="Save a screenshot of the window after --snapshot-delay-ms and exit (for verification)")
    parser.add_argument("--snapshot-delay-ms", type=int, default=2200,
                        help="Delay before capturing --snapshot-out (default: 2200 ms)")
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow(args)
    window.show()

    if args.snapshot_out is not None:
        def _capture_and_quit():
            args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(args.snapshot_out))
            window.close()

        QtCore.QTimer.singleShot(max(200, args.snapshot_delay_ms), _capture_and_quit)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
