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
import shlex
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from finger_selection import FingerSelector, HandObservation
from hand_simulation import FINGER_JOINTS, FingerMapper, finger_angles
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
            # Handedness tag near wrist
            wx, wy = pts[0]
            label = obs.handedness
            tx = max(8, min(width - 80, wx - 20))
            ty = max(24, min(height - 10, wy + 24))
            cv2.putText(frame_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55 * scale, (15, 15, 18), 3, cv2.LINE_AA)
            cv2.putText(frame_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55 * scale, (245, 248, 255), 1, cv2.LINE_AA)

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
        self._show_skeleton = True
        self._mirror = False
        self._rotate_deg = int(rotate_deg) % 360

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

        try:
            mapper = FingerMapper.from_scene(self._scene_path)
        except Exception as exc:  # noqa: BLE001
            self.status_changed.emit(f"无法读取场景配置: {exc}", False)
            return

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
                            self._reset_selector = False

                        if rotate_deg:
                            frame = rotate_frame(cv2, frame, rotate_deg)
                        if mirror:
                            frame = cv2.flip(frame, 1)
                        if do_reset:
                            selector.reset()

                        now_ms = (time.monotonic_ns() - started_ns) // 1_000_000
                        timestamp_ms = max(last_timestamp_ms + 1, now_ms)
                        last_timestamp_ms = timestamp_ms

                        rgb_for_mp = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_for_mp)
                        result = landmarker.detect_for_video(mp_img, timestamp_ms)
                        observations = hand_observations_from_result(result)
                        selection = selector.update(observations, timestamp_ms / 1000.0)

                        target_deg = None
                        raw_angles = None
                        if selection.state == "locked" and selection.observation is not None and selection.finger:
                            try:
                                fa = finger_angles(selection.observation.world_landmarks, selection.finger)
                                raw_angles = (fa.mcp, fa.abduction, fa.pip, fa.dip)
                                target_deg = mapper.targets(fa)
                            except ValueError:
                                target_deg = None

                        preview_deg = None
                        if target_deg is None and observations:
                            # Show live index-finger preview when not yet locked
                            preview_finger = selection.finger or "index"
                            try:
                                fa = finger_angles(observations[0].world_landmarks, preview_finger)
                                raw_angles = (fa.mcp, fa.abduction, fa.pip, fa.dip)
                                preview_deg = mapper.targets(fa)
                            except ValueError:
                                pass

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


# --------------------------------------------------------------- custom widgets

class VideoViewport(QtWidgets.QWidget):
    """Hardware-accelerated-feel aspect-preserving camera viewport with HUD badge."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self._pixmap: QtGui.QPixmap | None = None
        self._status_text = "等待手机摄像头视频流..."
        self._status_ok = False
        self._telemetry: CameraTelemetry | None = None

    def set_frame(self, image: QtGui.QImage, telemetry: CameraTelemetry) -> None:
        self._pixmap = QtGui.QPixmap.fromImage(image)
        self._telemetry = telemetry
        self.update()

    def set_status(self, text: str, ok: bool) -> None:
        self._status_text = text
        self._status_ok = ok
        self.update()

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
        else:
            painter.setPen(QtGui.QColor(160, 170, 185))
            font = painter.font()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, self._status_text)

        # Top-left translucent HUD pill
        self._draw_hud(painter)
        painter.end()

    def _draw_hud(self, painter: QtGui.QPainter) -> None:
        tel = self._telemetry
        if tel is None:
            title = "手机画面 · MediaPipe 骨骼"
            sub = self._status_text
            dot = QtGui.QColor(240, 180, 60)
        else:
            state_map = {
                "searching": "搜索中 (伸出单指左右摆动 3 次锁定)",
                "waving": f"锁定中 {tel.handedness or ''} {tel.finger or ''} ({tel.cycles}/3)",
                "locked": f"已锁定 {tel.handedness or ''} {tel.finger or ''}",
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

    def render_now(self) -> None:
        if self._renderer is None:
            return
        self._renderer.update_scene(self._data, camera=self._cam, scene_option=self._opt)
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
    background-color: #13161c;
    color: #e6ebf2;
    font-size: 12px;
}
QFrame#PanelCard {
    background-color: #1a1f28;
    border: 1px solid #2b3342;
    border-radius: 8px;
}
QFrame#PanelCard QLabel {
    background-color: transparent;
    border: none;
}
QToolBar {
    background-color: #181c24;
    border-bottom: 1px solid #2a3140;
    spacing: 6px;
    padding: 4px 8px;
}
QPushButton {
    background-color: #252c39;
    border: 1px solid #384357;
    border-radius: 5px;
    padding: 4px 10px;
    color: #e8edf5;
}
QPushButton:hover {
    background-color: #303a4c;
    border-color: #4f6180;
}
QPushButton:pressed {
    background-color: #1f2530;
}
QPushButton:checked {
    background-color: #235347;
    border-color: #3db895;
    color: #eafff7;
}
QLineEdit, QDoubleSpinBox {
    background-color: #101318;
    border: 1px solid #343e52;
    border-radius: 5px;
    padding: 3px 6px;
    color: #eef3fa;
}
QPushButton#TinyBtn {
    padding: 2px 6px;
    font-size: 11px;
}
QCheckBox {
    spacing: 5px;
    padding: 0 4px;
}
QSplitter::handle {
    background-color: #252c38;
    width: 4px;
}
QLabel#SectionTitle {
    font-weight: 600;
    color: #9bb4d4;
    font-size: 12px;
}
QLabel#MonoVal {
    font-family: "JetBrains Mono", "Fira Code", "DejaVu Sans Mono", monospace;
    font-size: 13px;
    font-weight: 600;
    color: #f0f5fc;
}
QLabel#SubMono {
    font-family: "JetBrains Mono", "Fira Code", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    color: #93a4bc;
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
        self.setWindowTitle("机械手指实时数字孪生 · 手机 MediaPipe 骨骼 & MuJoCo CAD (IMU 实测驱动)")
        self.resize(1540, 880)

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

        self._build_ui()
        self._bind_shortcuts()
        self._mujoco_view.set_cad_alignment(self._cad_zero_deg, self._cad_signs)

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

        # 30 Hz UI timer for MuJoCo rendering & IMU staleness watchdog
        self._render_timer = QtCore.QTimer(self)
        self._render_timer.setInterval(33)
        self._render_timer.timeout.connect(self._on_render_tick)
        self._render_timer.start()

    def _build_ui(self) -> None:
        # ---- Top toolbar ----
        tb = QtWidgets.QToolBar("Controls", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        tb.addWidget(QtWidgets.QLabel(" 视频源: "))
        self._source_edit = QtWidgets.QLineEdit(self._args.source)
        self._source_edit.setFixedWidth(135)
        self._source_edit.returnPressed.connect(self._apply_source)
        tb.addWidget(self._source_edit)

        btn_apply = QtWidgets.QPushButton("重连相机")
        btn_apply.clicked.connect(self._apply_source)
        tb.addWidget(btn_apply)

        self._btn_scrcpy = QtWidgets.QPushButton("手机推流 (scrcpy)")
        self._btn_scrcpy.setCheckable(True)
        self._btn_scrcpy.clicked.connect(self._toggle_scrcpy)
        tb.addWidget(self._btn_scrcpy)

        tb.addSeparator()

        self._chk_skeleton = QtWidgets.QCheckBox("MediaPipe 骨骼")
        self._chk_skeleton.setChecked(True)
        self._chk_skeleton.toggled.connect(lambda v: self._cam_worker.set_show_skeleton(v))
        tb.addWidget(self._chk_skeleton)

        self._chk_mirror = QtWidgets.QCheckBox("画面镜像")
        self._chk_mirror.setChecked(False)
        self._chk_mirror.toggled.connect(lambda v: self._cam_worker.set_mirror(v))
        tb.addWidget(self._chk_mirror)

        self._btn_rotate = QtWidgets.QPushButton(f"旋转: {self._rotate_deg}° (T)")
        self._btn_rotate.setToolTip("顺时针旋转手机画面 0°/90°/180°/270°（旋转后再做 MediaPipe 识别）")
        self._btn_rotate.clicked.connect(self._cycle_rotate)
        tb.addWidget(self._btn_rotate)

        btn_reselect = QtWidgets.QPushButton("重选目标指 (R)")
        btn_reselect.clicked.connect(self._reset_selection)
        tb.addWidget(btn_reselect)

        tb.addSeparator()

        tb.addWidget(QtWidgets.QLabel(" 3D视角: "))
        for key in ("oblique", "side", "front", "top"):
            btn = QtWidgets.QPushButton(str(CAMERA_PRESETS[key]["label"]).split()[0])
            btn.clicked.connect(lambda _chk=False, k=key: self._mujoco_view.apply_preset(k))
            tb.addWidget(btn)

        self._chk_sites = QtWidgets.QCheckBox("IMU点")
        self._chk_sites.setChecked(True)
        self._chk_sites.toggled.connect(lambda v: self._mujoco_view.set_visual_options(show_imu_sites=v))
        tb.addWidget(self._chk_sites)

        self._chk_markers = QtWidgets.QCheckBox("标定板")
        self._chk_markers.setChecked(False)
        self._chk_markers.toggled.connect(lambda v: self._mujoco_view.set_visual_options(show_markers=v))
        tb.addWidget(self._chk_markers)

        tb.addSeparator()

        btn_imu_reconn = QtWidgets.QPushButton("重连 IMU (SSH)")
        btn_imu_reconn.clicked.connect(lambda: self._imu_worker.request_reconnect())
        tb.addWidget(btn_imu_reconn)

        # ---- Main central layout ----
        central = QtWidgets.QWidget(self)
        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(10, 8, 10, 8)
        root_layout.setSpacing(8)

        # Dual live viewports
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, self)
        self._video_view = VideoViewport(self)
        self._mujoco_view = MuJoCoViewport(self._args.mjcf, self)
        splitter.addWidget(self._video_view)
        splitter.addWidget(self._mujoco_view)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root_layout.addWidget(splitter, stretch=5)

        # Bottom telemetry cards (IMU left-aligned with digital twin, MediaPipe with camera)
        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.setSpacing(10)

        mp_card = QtWidgets.QFrame()
        mp_card.setObjectName("PanelCard")
        mp_layout = QtWidgets.QVBoxLayout(mp_card)
        mp_layout.setContentsMargins(12, 8, 12, 8)
        mp_layout.setSpacing(6)
        mp_hdr = QtWidgets.QHBoxLayout()
        lbl_mp_title = QtWidgets.QLabel("MediaPipe 手部骨骼识别")
        lbl_mp_title.setObjectName("SectionTitle")
        self._lbl_mp_status = QtWidgets.QLabel("等待视频流...")
        self._lbl_mp_status.setObjectName("SubMono")
        mp_hdr.addWidget(lbl_mp_title)
        mp_hdr.addStretch(1)
        mp_hdr.addWidget(self._lbl_mp_status)
        mp_layout.addLayout(mp_hdr)

        mp_grid = QtWidgets.QGridLayout()
        mp_grid.setHorizontalSpacing(14)
        mp_grid.setVerticalSpacing(3)
        self._mp_val_labels: list[QtWidgets.QLabel] = []
        self._mp_raw_labels: list[QtWidgets.QLabel] = []
        raw_names = ("MCP屈伸", "横扫ABD", "PIP屈伸", "DIP屈伸")
        for col, (jdesc, rname) in enumerate(zip(JOINT_DESC, raw_names)):
            hdr = QtWidgets.QLabel(jdesc)
            hdr.setObjectName("SubMono")
            val = QtWidgets.QLabel("--.-°")
            val.setObjectName("MonoVal")
            raw = QtWidgets.QLabel(f"{rname}: --.-°")
            raw.setObjectName("SubMono")
            mp_grid.addWidget(hdr, 0, col)
            mp_grid.addWidget(val, 1, col)
            mp_grid.addWidget(raw, 2, col)
            self._mp_val_labels.append(val)
            self._mp_raw_labels.append(raw)
        mp_layout.addLayout(mp_grid)
        bottom_row.addWidget(mp_card, stretch=1)

        imu_card = QtWidgets.QFrame()
        imu_card.setObjectName("PanelCard")
        imu_layout = QtWidgets.QVBoxLayout(imu_card)
        imu_layout.setContentsMargins(12, 8, 12, 8)
        imu_layout.setSpacing(6)
        imu_hdr = QtWidgets.QHBoxLayout()
        lbl_imu_title = QtWidgets.QLabel("IMU 姿态估计器实测 → MuJoCo CAD 驱动")
        lbl_imu_title.setObjectName("SectionTitle")
        self._lbl_imu_status = QtWidgets.QLabel("等待 SSH 连接...")
        self._lbl_imu_status.setObjectName("SubMono")
        btn_preset_straight = QtWidgets.QPushButton("直立零位(J4+62°)")
        btn_preset_straight.setObjectName("TinyBtn")
        btn_preset_straight.clicked.connect(lambda: self._apply_cad_preset(DEFAULT_CAD_ZERO_DEG))
        btn_preset_zero = QtWidgets.QPushButton("CAD原零(0°)")
        btn_preset_zero.setObjectName("TinyBtn")
        btn_preset_zero.clicked.connect(lambda: self._apply_cad_preset((0.0, 0.0, 0.0, 0.0)))
        imu_hdr.addWidget(lbl_imu_title)
        imu_hdr.addWidget(btn_preset_straight)
        imu_hdr.addWidget(btn_preset_zero)
        imu_hdr.addStretch(1)
        imu_hdr.addWidget(self._lbl_imu_status)
        imu_layout.addLayout(imu_hdr)

        imu_grid = QtWidgets.QGridLayout()
        imu_grid.setHorizontalSpacing(12)
        imu_grid.setVerticalSpacing(3)
        self._imu_val_labels: list[QtWidgets.QLabel] = []
        self._imu_sub_labels: list[QtWidgets.QLabel] = []
        self._cad_offset_spins: list[QtWidgets.QDoubleSpinBox] = []
        self._cad_sign_btns: list[QtWidgets.QPushButton] = []
        for col, jdesc in enumerate(JOINT_DESC):
            hdr = QtWidgets.QLabel(jdesc)
            hdr.setObjectName("SubMono")
            val = QtWidgets.QLabel("--.-°")
            val.setObjectName("MonoVal")
            sub = QtWidgets.QLabel("ω: --.-°/s · STALE")
            sub.setObjectName("SubMono")

            adj_row = QtWidgets.QHBoxLayout()
            adj_row.setContentsMargins(0, 0, 0, 0)
            adj_row.setSpacing(4)
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-180.0, 180.0)
            spin.setSingleStep(1.0)
            spin.setDecimals(1)
            spin.setSuffix("°")
            spin.setPrefix("零偏 ")
            spin.setToolTip("CAD零位相对实机机械零位的静态偏置角度")
            spin.setValue(self._cad_zero_deg[col])
            spin.valueChanged.connect(self._on_cad_alignment_changed)
            sign_btn = QtWidgets.QPushButton("-q" if self._cad_signs[col] < 0 else "+q")
            sign_btn.setObjectName("TinyBtn")
            sign_btn.setFixedWidth(32)
            sign_btn.setToolTip("切换该轴 CAD 相对 IMU bench_fwd 的旋转方向 (-q / +q)")
            sign_btn.clicked.connect(lambda _chk=False, i=col: self._toggle_cad_sign(i))
            adj_row.addWidget(spin, stretch=1)
            adj_row.addWidget(sign_btn, stretch=0)

            imu_grid.addWidget(hdr, 0, col)
            imu_grid.addWidget(val, 1, col)
            imu_grid.addWidget(sub, 2, col)
            imu_grid.addLayout(adj_row, 3, col)
            self._imu_val_labels.append(val)
            self._imu_sub_labels.append(sub)
            self._cad_offset_spins.append(spin)
            self._cad_sign_btns.append(sign_btn)
        imu_layout.addLayout(imu_grid)
        bottom_row.addWidget(imu_card, stretch=1)

        root_layout.addLayout(bottom_row, stretch=0)
        self.setCentralWidget(central)

    def _bind_shortcuts(self) -> None:
        QtGui.QShortcut(QtGui.QKeySequence("R"), self, self._reset_selection)
        QtGui.QShortcut(QtGui.QKeySequence("T"), self, self._cycle_rotate)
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
        self._btn_rotate.setText(f"旋转: {self._rotate_deg}° (T)")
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

    # ---- slots ----

    @QtCore.Slot(QtGui.QImage, object)
    def _on_camera_frame(self, image: QtGui.QImage, tel: CameraTelemetry) -> None:
        self._video_view.set_frame(image, tel)
        if tel.selection_state == "locked" and tel.target_deg is not None:
            mode_tag = f"已锁定 {tel.handedness} {tel.finger} · {tel.fps:.1f} FPS"
            vals = tel.target_deg
            val_style = "color: #5cf09d;"
        elif tel.preview_deg is not None:
            mode_tag = f"未锁定(预览 {tel.finger or 'index'}) · 手数:{tel.hand_count} · {tel.fps:.1f} FPS"
            vals = tel.preview_deg
            val_style = "color: #7cc9ff;"
        else:
            mode_tag = f"搜索中 · 手数:{tel.hand_count} · {tel.fps:.1f} FPS"
            vals = None
            val_style = "color: #93a4bc;"
        self._lbl_mp_status.setText(mode_tag)

        raw_names = ("MCP", "ABD", "PIP", "DIP")
        for idx in range(4):
            if vals is not None:
                self._mp_val_labels[idx].setText(f"{vals[idx]:+6.1f}°")
                self._mp_val_labels[idx].setStyleSheet(val_style)
            else:
                self._mp_val_labels[idx].setText("  --.-°")
                self._mp_val_labels[idx].setStyleSheet("color: #6b7a90;")
            if tel.raw_angles_deg is not None:
                self._mp_raw_labels[idx].setText(f"{raw_names[idx]}: {tel.raw_angles_deg[idx]:+5.1f}°")
            else:
                self._mp_raw_labels[idx].setText(f"{raw_names[idx]}:  --.-°")

    @QtCore.Slot(str, bool)
    def _on_camera_status(self, message: str, ok: bool) -> None:
        self._video_view.set_status(message, ok)
        if not ok:
            self._lbl_mp_status.setText(message)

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
            f"实测在线 ({self._imu_hz:.1f} Hz · bench FWD)"
            if any_valid
            else "IMU 初始化/静止校准中 (无有效四轴解算)"
        )
        self._lbl_imu_status.setText(status)
        self._mujoco_view.set_imu_pose(pos_rad, valid, is_live=True, hz=self._imu_hz, status_text=status)

        for idx, name in enumerate(JOINT_NAMES):
            p = pos_rad[idx] if idx < len(pos_rad) else None
            v = vel_rad[idx] if idx < len(vel_rad) else None
            ok = bool(valid[idx]) if idx < len(valid) else False
            diag = self._imu_diag.get(name, {})
            sigma = diag.get("values", {}).get("sigma_deg")
            lvl = diag.get("level")
            lvl_tag = {0: "OK", 1: "WARN", 2: "ERR", 3: "STALE"}.get(lvl, "LIVE" if ok else "STALE")
            if ok and p is not None:
                self._imu_val_labels[idx].setText(f"{math.degrees(p):+6.1f}°")
                color = "#5cf09d" if lvl in (None, 0) else "#f5c25b"
                self._imu_val_labels[idx].setStyleSheet(f"color: {color};")
            else:
                self._imu_val_labels[idx].setText("  --.-°")
                self._imu_val_labels[idx].setStyleSheet("color: #7c899e;")
            vel_txt = f"{math.degrees(v):+5.1f}°/s" if v is not None else " --.-°/s"
            sig_txt = f" σ={sigma:.1f}°" if isinstance(sigma, (int, float)) else ""
            self._imu_sub_labels[idx].setText(f"ω:{vel_txt}{sig_txt} · {lvl_tag}")

    @QtCore.Slot(dict)
    def _on_imu_diag(self, msg: dict) -> None:
        joints = msg.get("joints")
        if isinstance(joints, dict):
            self._imu_diag = joints

    @QtCore.Slot(str, bool)
    def _on_imu_status(self, message: str, ok: bool) -> None:
        self._imu_conn_text = message
        self._lbl_imu_status.setText(message)
        if not ok or self._imu_last_recv == 0.0:
            self._mujoco_view.set_imu_status(message, is_live=False)

    def _on_render_tick(self) -> None:
        if self._imu_last_recv > 0 and (time.monotonic() - self._imu_last_recv) > 0.8:
            stale_msg = f"IMU 数据超时 (>0.8s) · {self._imu_conn_text}"
            self._lbl_imu_status.setText(stale_msg)
            self._mujoco_view.set_imu_status(stale_msg, is_live=False)
            self._imu_last_recv = 0.0
        self._mujoco_view.tick_render()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self._render_timer.stop()
        self._cam_worker.stop()
        self._imu_worker.stop()
        # Stop scrcpy first so a blocking capture.read() on /dev/video2 unblocks promptly.
        self._scrcpy.stop()
        self._cam_worker.wait(5000)
        self._imu_worker.wait(5000)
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
