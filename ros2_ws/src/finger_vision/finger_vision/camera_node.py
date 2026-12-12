"""Rectified camera source publishing /finger/camera/image_rect and /finger/camera/camera_info."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

from finger_vision.jetson_stamped import JetsonStampReceiver

PROFILE_SCHEMA = "finger-camera-intrinsics-1"
ASPECT_TOLERANCE = 0.005  # allow integer resize rounding, not a different crop
CAPTURE_STAMP_TOPIC = "/finger/camera/capture_stamp"


def _as_size(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise RuntimeError(f"{name} must be [width, height], got {value!r}")
    try:
        width, height = int(value[0]), int(value[1])
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must contain integers, got {value!r}") from exc
    if width <= 0 or height <= 0:
        raise RuntimeError(f"{name} must be positive, got {value!r}")
    return width, height


class CameraNode(Node):
    def __init__(self):
        super().__init__("finger_camera")
        self.declare_parameter(
            "source", "usb")  # usb|jetson|jetson-tcp|jetson-udp|jetson-stamped|file|gst|ros
        self.declare_parameter("device", "/dev/video0")
        self.declare_parameter("file", "")
        self.declare_parameter("gst_pipeline", "")
        self.declare_parameter("intrinsics", "")
        self.declare_parameter("frame_id", "camera_optical_frame")
        self.declare_parameter("width", 960)
        self.declare_parameter("height", 720)
        self.declare_parameter("fps", 8.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("stamp_delay_s", 0.0)
        self.declare_parameter("input_image_topic", "/camera/image_raw")
        self.declare_parameter("preprocess", "gray_clahe")
        self.declare_parameter("max_frame_age_s", 0.5)
        self.declare_parameter("max_network_rtt_s", 0.020)
        self.declare_parameter("transport_stats_period_s", 2.0)
        self.declare_parameter("reconnect_delay_s", 0.5)
        self.declare_parameter("request_timeout_s", 2.0)
        p = lambda name: self.get_parameter(name).value

        self.source = str(p("source"))
        if self.source not in ("usb", "jetson", "jetson-tcp", "jetson-udp",
                               "jetson-stamped", "file", "gst", "ros"):
            raise RuntimeError(f"unknown camera source {self.source!r}")
        stamp_delay_s = float(p("stamp_delay_s"))
        if self.source == "jetson-stamped" and stamp_delay_s != 0.0:
            raise RuntimeError(
                "source:=jetson-stamped maps the device capture clock per frame; "
                f"stamp_delay_s must be 0, got {stamp_delay_s!r}")
        self.stamp_delay_ns = int(round(stamp_delay_s * 1e9))
        self.frame_id = str(p("frame_id"))
        if self.source != "ros" and not self.frame_id:
            self.frame_id = "camera_optical_frame"
        self.file_path = str(p("file"))
        self.loop = bool(p("loop"))
        self.preprocess = str(p("preprocess"))
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.profile_k, self.profile_d, self.profile_size, profile_path = \
            self._load_profile(str(p("intrinsics")))
        self.bridge = CvBridge()
        self.k = None
        self.width = self.height = None
        self.info = None
        self.map1 = self.map2 = None
        self.capture = None
        self.receiver = None
        self.capture_stamp_pub = None
        self._closing = threading.Event()
        self._latest_lock = threading.Lock()
        self._latest_frame = None
        self._stop_reader = False
        self._reader_thread = None

        output_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.image_pub = self.create_publisher(
            Image, "/finger/camera/image_rect", output_qos)
        self.info_pub = self.create_publisher(
            CameraInfo, "/finger/camera/camera_info", output_qos)
        if self.source == "jetson-stamped":
            self.capture_stamp_pub = self.create_publisher(
                TimeMsg, CAPTURE_STAMP_TOPIC, output_qos)

        if self.source == "ros":
            topic = str(p("input_image_topic"))
            self.create_subscription(Image, topic, self.on_ros_image,
                                     qos_profile_sensor_data)
            self.get_logger().info(
                f"external ROS camera source: {topic}; preserving source stamps")
        elif self.source == "jetson-stamped":
            host, port = self._stamped_endpoint(str(p("device")))
            fps = float(p("fps"))
            if not np.isfinite(fps) or fps <= 0:
                raise RuntimeError("jetson-stamped needs a positive finite fps")
            self._period_ns = round(1e9 / fps)
            self._next_capture_ns = 0
            max_rtt_ns = int(round(float(p("max_network_rtt_s")) * 1e9))
            max_frame_age_ns = int(round(float(p("max_frame_age_s")) * 1e9))
            if max_rtt_ns <= 0 or max_frame_age_ns <= 0:
                raise RuntimeError(
                    "max_network_rtt_s and max_frame_age_s must be positive")
            self.receiver = JetsonStampReceiver(
                host, port, self._on_stamped_frame,
                max_rtt_ns=max_rtt_ns,
                max_frame_age_ns=max_frame_age_ns,
                response_timeout_s=float(p("request_timeout_s")),
                reconnect_delay_s=float(p("reconnect_delay_s")),
                log=self._receiver_log)
            stats_period = float(p("transport_stats_period_s"))
            if stats_period > 0:
                self.create_timer(stats_period, self._log_transport_stats)
            self.get_logger().info(
                f"jetson-stamped transport {host}:{port}: per-frame device capture "
                f"clock mapped to host Unix time; network RTT <= "
                f"{max_rtt_ns / 1e6:.1f} ms, max frame age "
                f"{max_frame_age_ns / 1e6:.0f} ms")
            self.receiver.start()
        else:
            self.capture = self._open(self.source, str(p("device")), self.file_path,
                                      str(p("gst_pipeline")), int(p("width")),
                                      int(p("height")), float(p("fps")))
            if not self.capture.isOpened():
                raise RuntimeError(
                    f"camera source {self.source!r} did not open "
                    "(check device/file/pipeline and the GStreamer plugins)")
            fps = float(p("fps"))
            if self.source != "file":
                self._reader_thread = threading.Thread(target=self._drain_loop, daemon=True)
                self._reader_thread.start()
            self.create_timer(1.0 / (fps if fps > 0 else 8.0), self.tick)
        if self.source in ("jetson", "jetson-tcp", "jetson-udp", "gst"):
            self.get_logger().warning(
                "H.264/transport sources carry no source capture timestamp; stamps are "
                f"host receive time minus stamp_delay_s={self.stamp_delay_ns / 1e9:.3f}. "
                "The true source time cannot be reconstructed from legacy H.264; "
                "use source:=jetson-stamped or source:=ros if source time matters.")
        self.get_logger().info(
            f"camera up: {self.source}; intrinsics {profile_path} "
            f"({self.profile_size[0]}x{self.profile_size[1]})")

    @staticmethod
    def _stamped_endpoint(device):
        host, separator, port_text = str(device).rpartition(":")
        if not separator or not host or not port_text.isdigit():
            raise RuntimeError(
                f"source:=jetson-stamped needs device:=host:port, got {device!r}")
        port = int(port_text)
        if not 0 < port < 65536:
            raise RuntimeError(
                f"source:=jetson-stamped device port out of range: {device!r}")
        return host, port

    @staticmethod
    def _load_profile(path):
        if not path:
            raise RuntimeError(
                "camera intrinsics are required: pass intrinsics:=<measured "
                "finger-camera-intrinsics-1 JSON> (for example "
                "/ws/simulation/results/jetson-camera-intrinsics.json on the Jetson). "
                "The nominal fallback was removed.")
        profile_path = Path(path)
        if not profile_path.is_file():
            raise RuntimeError(f"camera intrinsics profile not found: {path}")
        try:
            profile = json.loads(profile_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot read camera intrinsics {path}: {exc}") from exc
        if profile.get("schema") != PROFILE_SCHEMA:
            raise RuntimeError(f"{path}: schema must be {PROFILE_SCHEMA!r}")
        if profile.get("status") != "ready":
            raise RuntimeError(
                f"{path}: calibration status is {profile.get('status')!r}, not 'ready'")
        if (profile.get("measured") is False
                or "nominal" in str(profile.get("source", "")).lower()):
            raise RuntimeError(f"{path}: profile is marked nominal/unmeasured")
        image_size = _as_size(profile.get("image_size"), f"{path}: image_size")
        try:
            k = np.asarray(profile["K"], dtype=float).reshape(3, 3)
            d = np.asarray(profile["distortion"], dtype=float).ravel()
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{path}: invalid K/distortion") from exc
        if not np.all(np.isfinite(k)) or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise RuntimeError(f"{path}: K must be finite with positive focal lengths")
        if not np.all(np.isfinite(d)):
            raise RuntimeError(f"{path}: distortion must be finite")
        return k, d, image_size, str(profile_path)

    @staticmethod
    def _open(source, device, file, pipeline, width, height, fps):
        if source == "usb":
            capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if width > 0:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height > 0:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps > 0:
                capture.set(cv2.CAP_PROP_FPS, fps)
            return capture
        if source == "file":
            if not file:
                raise RuntimeError("source:=file needs file:=<path>")
            return cv2.VideoCapture(file)
        if source == "gst":
            if not pipeline:
                raise RuntimeError("source:=gst needs gst_pipeline:=<pipeline>")
            return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if source == "jetson-udp":
            port = device.rsplit(":", 1)[-1] if ":" in device else "8081"
            url = f"udp://0.0.0.0:{port}?overrun_nonfatal=1&fifo_size=500000"
            capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture
        if source == "jetson":
            pipeline = pipeline or (
                f'rtspsrc location="{device}" latency=0 ! rtph264depay ! h264parse ! '
                "avdec_h264 ! videoconvert ! appsink drop=true max-buffers=1 sync=false")
        else:  # jetson-tcp: SSH forwards the Jetson H.264/Matroska stream to host:port
            host, port = (device.rsplit(":", 1) if ":" in device
                          else ("127.0.0.1", "8081"))
            pipeline = pipeline or (
                f"tcpclientsrc host={host} port={port} ! matroskademux ! "
                "avdec_h264 ! videoconvert ! appsink drop=true max-buffers=1 sync=false")
        return cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

    def _configure(self, width, height):
        profile_w, profile_h = self.profile_size
        aspect_profile = profile_w / profile_h
        aspect_actual = width / height
        if abs(aspect_actual - aspect_profile) > ASPECT_TOLERANCE * aspect_profile:
            raise RuntimeError(
                f"intrinsics profile {profile_w}x{profile_h} "
                f"(aspect {aspect_profile:.4f}) does not match the {width}x{height} "
                f"capture (aspect {aspect_actual:.4f}); measure this camera/resolution")
        sx, sy = width / profile_w, height / profile_h
        k = self.profile_k.copy()
        k[0, 0] *= sx
        k[1, 1] *= sy
        k[0, 2] *= sx
        k[1, 2] *= sy
        self.k = k
        self.width, self.height = width, height
        if np.any(self.profile_d != 0.0):
            self.map1, self.map2 = cv2.initUndistortRectifyMap(
                k, self.profile_d, None, k, (width, height), cv2.CV_16SC2)
        else:
            self.map1 = self.map2 = None
        info = CameraInfo()
        info.width, info.height = width, height
        info.distortion_model = "plumb_bob"
        info.k = k.ravel().tolist()
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [k[0, 0], 0.0, k[0, 2], 0.0,
                  0.0, k[1, 1], k[1, 2], 0.0,
                  0.0, 0.0, 1.0, 0.0]
        self.info = info
        self.get_logger().info(
            f"rectified {width}x{height} from profile {profile_w}x{profile_h} "
            f"(fx={k[0, 0]:.2f} fy={k[1, 1]:.2f} cx={k[0, 2]:.2f} cy={k[1, 2]:.2f})"
            + ("" if self.map1 is not None
               else "; measured distortion is zero, rectification is identity"))

    def _stamp(self):
        now = time.time_ns()
        if self.source == "usb":
            # OpenCV's V4L2 backend exposes v4l2_buffer.timestamp in ms.
            # Most drivers use CLOCK_MONOTONIC; some report Unix time.
            mono = time.monotonic_ns()
            ms = self.capture.get(cv2.CAP_PROP_POS_MSEC)
            if np.isfinite(ms) and ms > 0:
                raw = round(ms * 1_000_000)
                if -50_000_000 <= now - raw <= 10_000_000_000:
                    return Time(nanoseconds=raw).to_msg()
                if -50_000_000 <= mono - raw <= 10_000_000_000:
                    return Time(nanoseconds=now - mono + raw).to_msg()
            self.get_logger().warn("no usable V4L2 timestamp; stamping on receipt",
                                   throttle_duration_sec=5.0)
        return Time(nanoseconds=now - self.stamp_delay_ns).to_msg()

    def _publish(self, frame, stamp, frame_id):
        if self.preprocess != "none":
            if frame.ndim == 3:
                code = (cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4
                        else cv2.COLOR_BGR2GRAY)
                frame = cv2.cvtColor(frame, code)
        else:
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if (self.info is None or frame.shape[1] != self.width
                or frame.shape[0] != self.height):
            self._configure(frame.shape[1], frame.shape[0])
        rectified = frame if self.map1 is None else cv2.remap(
            frame, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)
        if self.preprocess == "gray_clahe":
            rectified = self._clahe.apply(rectified)
        elif self.preprocess == "adaptive_binary":
            rectified = cv2.adaptiveThreshold(
                rectified, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 21, 5)
        encoding = "mono8" if self.preprocess != "none" else "bgr8"
        image = self.bridge.cv2_to_imgmsg(rectified, encoding=encoding)
        image.header.stamp = stamp
        image.header.frame_id = frame_id
        if self.capture_stamp_pub is not None:
            self.capture_stamp_pub.publish(stamp)
        self.image_pub.publish(image)
        info = self.info
        info.header.stamp = stamp
        info.header.frame_id = frame_id
        self.info_pub.publish(info)

    def _on_stamped_frame(self, frame, timing):
        if self._closing.is_set():
            return
        # Bound detector load without buffering or restamping. Advance the
        # deadline by the requested period, tolerating small clock jitter.
        stamp = timing.host_ns
        if stamp + 5_000_000 < self._next_capture_ns:
            return
        self._next_capture_ns = max(self._next_capture_ns + self._period_ns,
                                    stamp + self._period_ns // 2)
        self._publish(frame, Time(nanoseconds=stamp).to_msg(), self.frame_id)

    def _receiver_log(self, level, text):
        logger = self.get_logger()
        if level == "warn":
            logger.warn(text, throttle_duration_sec=5.0)
        elif level == "info":
            logger.info(text)
        else:
            logger.debug(text)

    def _log_transport_stats(self):
        stats = self.receiver.stats.snapshot()
        if stats["frames"] == 0 and stats["drops"] == 0:
            return
        reasons = ",".join(
            f"{reason}:{count}" for reason, count in sorted(stats["drop_reasons"].items()))
        offset = stats["offset_s"]
        offset_text = "n/a" if offset is None else f"{offset:+.6f} s"
        self.get_logger().info(
            f"jetson-stamped transport: frames={stats['frames']} "
            f"drops={stats['drops']}{' (' + reasons + ')' if reasons else ''} "
            f"rtt={stats['rtt_mean_ms']:.2f}/{stats['rtt_max_ms']:.2f} ms "
            f"age={stats['age_mean_ms']:.1f}/{stats['age_max_ms']:.1f} ms "
            f"offset={offset_text} "
            f"total={stats['total_frames']}/{stats['total_drops']}")

    def close(self):
        self._closing.set()
        if self.receiver is not None:
            self.receiver.close()
        if self.capture is not None:
            self.capture.release()

    def _drain_loop(self):
        while not self._stop_reader and self.capture is not None:
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.01)
                continue
            stamp = self._stamp()
            with self._latest_lock:
                self._latest_frame = (frame, stamp)

    def tick(self):
        if self._reader_thread is not None:
            with self._latest_lock:
                item = self._latest_frame
                self._latest_frame = None
            if item is None:
                return
            self._publish(item[0], item[1], self.frame_id)
            return
        ok, frame = self.capture.read()
        if not ok:
            if self.loop and self.file_path:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            elif not self.file_path:
                self.get_logger().warn("camera read failed", throttle_duration_sec=5.0)
            return
        self._publish(frame, self._stamp(), self.frame_id)

    def on_ros_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as error:  # noqa: BLE001 - odd encoding from an external driver
            self.get_logger().warn(f"external image conversion failed: {error}")
            return
        stamp = msg.header.stamp
        if stamp.sec < 1_500_000_000:
            self.get_logger().warn("external image has no Unix timestamp; dropping frame",
                                   throttle_duration_sec=5.0)
            return
        frame_id = self.frame_id or msg.header.frame_id or "camera_optical_frame"
        self._publish(frame, stamp, frame_id)


def main(argv=None):
    rclpy.init(args=argv)
    node = CameraNode()
    try:
        rclpy.spin(node)
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()
