#!/usr/bin/env python3
"""Read-only ROS dashboard for the finger.

The node only subscribes to the existing topics and publishes the same target /
stop / arm topics the other nodes already consume. It does not change any
backend node logic.

Run inside the finger-ros container with ROS_DOMAIN_ID=42 and
RMW_IMPLEMENTATION=rmw_fastrtps_cpp, then open http://<host>:8080/.
"""
from __future__ import annotations

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from diagnostic_msgs.msg import DiagnosticArray
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String, UInt32MultiArray
from apriltag_msgs.msg import AprilTagDetectionArray

NAMES = ("J1", "J2", "J3", "J4")
# Bench travel used by control.launch.py. The pose controller is the authority;
# this table only gives the dashboard an early, readable rejection.
TRAVEL = {
    "J1": (-90.0, 90.0),
    "J2": (-10.0, 30.0),
    "J3": (0.0, 90.0),
    "J4": (-90.0, 90.0),
}
FEEDBACK_SOURCES = ["all", "fused", "optical", "imu_gravity", "unavailable"]


def _level_value(level) -> int:
    if isinstance(level, (bytes, bytearray)):
        return int(level[0]) if level else 0
    return int(level)


class DashboardNode(Node):
    def __init__(self) -> None:
        super().__init__("finger_dashboard")
        self.lock = threading.Lock()
        self.state = {
            "pose": {
                "positions_deg": [None] * 4,
                "status": "",
                "result": "",
                "updated": None,
            },
            "joints": {
                name: {
                    "estimate_deg": None,
                    "source": "unavailable",
                    "vision_update": "",
                    "diagnostic_level": 3,
                    "diagnostic_message": "no data",
                    "target_status": "",
                    "updated": None,
                }
                for name in NAMES
            },
            "firmware": {
                "armed": False,
                "fault": False,
                "model_deg": [None] * 4,
                "updated": None,
            },
            "tags": [],
            "tags_updated": None,
            "imu": [
                {"channel": ch, "state": None, "address": None,
                 "who": None, "sequence": None}
                for ch in range(4)
            ],
            "fault_log": [],
            "feedback_sources": FEEDBACK_SOURCES,
            "travel": {name: list(TRAVEL[name]) for name in NAMES},
        }

        self.target_pub = self.create_publisher(
            Float64MultiArray, "/finger/pose/target", 10)
        self.stop_pub = self.create_publisher(
            Bool, "/finger/pose/stop", 10)
        self.arm_pub = self.create_publisher(Bool, "/finger/arm", 10)

        self.create_subscription(
            JointState, "/finger/pose/state", self.on_pose_state, 10)
        for name in NAMES:
            topic = f"/finger/{name.lower()}"
            self.create_subscription(
                JointState, topic + "/estimate",
                lambda msg, name=name: self.on_estimate(name, msg), 10)
            self.create_subscription(
                DiagnosticArray, topic + "/diagnostics",
                lambda msg, name=name: self.on_diagnostics(name, msg), 10)
            self.create_subscription(
                String, topic + "/target_status",
                lambda msg, name=name: self.on_target_status(name, msg), 10)
        self.create_subscription(
            String, "/finger/pose/status", self.on_pose_status, 10)
        self.create_subscription(
            String, "/finger/pose/result", self.on_pose_result,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(
            Bool, "/finger/motors/armed", self.on_armed,
            qos_profile_sensor_data)
        self.create_subscription(
            Bool, "/finger/motors/fault", self.on_fault,
            qos_profile_sensor_data)
        self.create_subscription(
            JointState, "/finger/motors/state", self.on_motors_state,
            qos_profile_sensor_data)
        self.create_subscription(
            UInt32MultiArray, "/finger/imu/status", self.on_imu_status,
            qos_profile_sensor_data)
        self.create_subscription(
            AprilTagDetectionArray, "/finger/tags", self.on_tags, 10)

    # ------------------------------------------------------------- helpers
    def _add_log_locked(self, source: str, level: str, message: str) -> None:
        entry = {
            "time": time.strftime("%H:%M:%S"),
            "ts": time.time(),
            "source": source,
            "level": level,
            "message": message,
        }
        log = self.state["fault_log"]
        log.append(entry)
        if len(log) > 100:
            del log[:-100]

    def _add_log(self, source: str, level: str, message: str) -> None:
        with self.lock:
            self._add_log_locked(source, level, message)

    def state_json(self) -> str:
        with self.lock:
            return json.dumps(self.state, ensure_ascii=False)

    # --------------------------------------------------------- subscribers
    def on_pose_state(self, msg: JointState) -> None:
        values = [math.degrees(v) if math.isfinite(v) else None
                  for v in list(msg.position)[:4]]
        with self.lock:
            self.state["pose"]["positions_deg"] = values
            self.state["pose"]["updated"] = time.time()

    def on_estimate(self, name: str, msg: JointState) -> None:
        value = None
        if msg.position and math.isfinite(msg.position[0]):
            value = math.degrees(msg.position[0])
        with self.lock:
            joint = self.state["joints"][name]
            joint["estimate_deg"] = value
            joint["updated"] = time.time()

    def on_diagnostics(self, name: str, msg: DiagnosticArray) -> None:
        if not msg.status:
            return
        status = msg.status[0]
        values = {kv.key: kv.value for kv in status.values}
        level = _level_value(status.level)
        with self.lock:
            joint = self.state["joints"][name]
            joint["source"] = values.get("estimate_source", "unavailable")
            joint["vision_update"] = values.get("vision_update", "")
            joint["diagnostic_level"] = level
            joint["diagnostic_message"] = status.message
            joint["updated"] = time.time()
            if level != 0:
                self._add_log_locked(name, f"diag/{level}", status.message)

    def on_target_status(self, name: str, msg: String) -> None:
        with self.lock:
            joint = self.state["joints"][name]
            joint["target_status"] = msg.data
            joint["updated"] = time.time()
            self._add_log_locked(name, "target_status", msg.data)

    def on_pose_status(self, msg: String) -> None:
        with self.lock:
            self.state["pose"]["status"] = msg.data
            self.state["pose"]["updated"] = time.time()
            self._add_log_locked("pose", "status", msg.data)

    def on_pose_result(self, msg: String) -> None:
        with self.lock:
            self.state["pose"]["result"] = msg.data
            self.state["pose"]["updated"] = time.time()
            self._add_log_locked("pose", "result", msg.data)

    def on_armed(self, msg: Bool) -> None:
        armed = bool(msg.data)
        with self.lock:
            old = self.state["firmware"]["armed"]
            self.state["firmware"]["armed"] = armed
            if old != armed:
                self._add_log_locked("firmware", "armed", str(armed))

    def on_fault(self, msg: Bool) -> None:
        fault = bool(msg.data)
        with self.lock:
            old = self.state["firmware"]["fault"]
            self.state["firmware"]["fault"] = fault
            if old != fault:
                self._add_log_locked("firmware", "fault", str(fault))

    def on_motors_state(self, msg: JointState) -> None:
        values = [math.degrees(v) if math.isfinite(v) else None
                  for v in list(msg.position)[:4]]
        with self.lock:
            self.state["firmware"]["model_deg"] = values
            self.state["firmware"]["updated"] = time.time()

    def on_tags(self, msg: AprilTagDetectionArray) -> None:
        tags = []
        for detection in msg.detections:
            tags.append({
                "id": int(detection.id),
                "family": detection.family,
                "center": [float(detection.centre.x),
                           float(detection.centre.y)],
                "margin": float(detection.decision_margin),
            })
        with self.lock:
            self.state["tags"] = tags
            self.state["tags_updated"] = time.time()

    def on_imu_status(self, msg: UInt32MultiArray) -> None:
        data = list(msg.data)
        rows = []
        with self.lock:
            for ch in range(4):
                base = ch * 4
                if base + 3 >= len(data):
                    continue
                row = {
                    "channel": ch,
                    "state": int(data[base]),
                    "address": int(data[base + 1]),
                    "who": int(data[base + 2]),
                    "sequence": int(data[base + 3]),
                }
                rows.append(row)
                if row["state"] != 0:
                    self._add_log_locked(
                        f"imu/ch{ch}", "imu",
                        f"state={row['state']} addr=0x{row['address']:02x} "
                        f"who=0x{row['who']:02x}")
            self.state["imu"] = rows
            self.state["imu_updated"] = time.time()

    # ------------------------------------------------------------ commands
    def publish_target(self, angles: list[float | None]) -> None:
        msg = Float64MultiArray()
        msg.data = [float("nan") if v is None else float(v) for v in angles]
        self.target_pub.publish(msg)
        with self.lock:
            shown = "，".join(
                f"{name} " + ("跳过" if math.isnan(v) else f"{v:.1f}°")
                for name, v in zip(NAMES, msg.data))
            self._add_log_locked("ui", "target", shown)

    def publish_stop(self) -> None:
        self.stop_pub.publish(Bool(data=True))
        self._add_log("ui", "stop", "已请求急停")

    def publish_arm(self, armed: bool) -> None:
        self.arm_pub.publish(Bool(data=bool(armed)))
        self._add_log("ui", "arm", "已使能" if armed else "已解除使能")


class DashboardHandler(BaseHTTPRequestHandler):
    node: DashboardNode
    html_path: Path

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _publish(self, action) -> bool:
        try:
            action()
            return True
        except Exception as error:  # noqa: BLE001 - surface ROS state to the UI
            self._send(503, ("ROS 发布失败：" + str(error)).encode(),
                       "text/plain; charset=utf-8")
            return False

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            try:
                body = self.html_path.read_bytes()
            except OSError:
                self._send(500, b"dashboard.html missing", "text/plain")
                return
            self._send(200, body, "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, self.node.state_json().encode(),
                       "application/json; charset=utf-8")
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"
            payload = json.loads(body or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._send(400, b"invalid json", "text/plain")
            return
        if not isinstance(payload, dict):
            self._send(400, b"json object required", "text/plain")
            return

        if self.path == "/api/target":
            angles = payload.get("angles")
            if not isinstance(angles, list) or len(angles) != 4:
                self._send(400, b"angles must be a 4-element list",
                           "text/plain")
                return
            parsed: list[float | None] = []
            for index, value in enumerate(angles):
                if value is None or value == "nan":
                    parsed.append(None)
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    self._send(400, f"angles[{index}] is not a number".encode(),
                               "text/plain")
                    return
                if not math.isfinite(number):
                    self._send(400, f"angles[{index}] is not finite".encode(),
                               "text/plain")
                    return
                parsed.append(number)
            for name, value in zip(NAMES, parsed):
                if value is None:
                    continue
                low, high = TRAVEL[name]
                if not low <= value <= high:
                    message = (f"{name} {value:+.1f} outside "
                               f"{low:+.0f}..{high:+.0f}")
                    self._send(400, message.encode(), "text/plain")
                    return
            if not self._publish(lambda: self.node.publish_target(parsed)):
                return
            self._send(200, b'{"ok":true}', "application/json")
        elif self.path == "/api/stop":
            if not self._publish(self.node.publish_stop):
                return
            self._send(200, b'{"ok":true}', "application/json")
        elif self.path == "/api/arm":
            armed = payload.get("armed")
            if not isinstance(armed, bool):
                self._send(400, b"armed must be true or false", "text/plain")
                return
            if not self._publish(lambda: self.node.publish_arm(armed)):
                return
            self._send(200, b'{"ok":true}', "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--html", default=str(Path(__file__).with_name("dashboard.html")))
    args = parser.parse_args()

    rclpy.init()
    node = DashboardNode()
    DashboardHandler.node = node
    DashboardHandler.html_path = Path(args.html)

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()
    print(f"dashboard: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
