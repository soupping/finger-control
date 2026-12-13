"""Whole-finger pose planner backed by the simplified CAD link model.

The node keeps the kinematics-only MuJoCo model in sync with the EKF joint
estimates, so the virtual finger shows the measured pose.  Motion requests are
accepted as joint-space targets, converted to per-axis deltas, and dispatched
through the existing ``pose_controller`` one axis at a time in J1 -> J4 order.

Public inputs
  ``/finger/pose/plan``       Float64MultiArray, absolute joint degrees (NaN = skip)
  ``/finger/pose/relative``   Float64MultiArray, relative joint degrees (NaN = skip)
  ``/finger/pose/home``       std_srvs/Trigger, all four joints to zero

Internal output
  ``/finger/pose/target``     one finite axis and three NaNs for pose_controller

Display/state outputs
  ``/finger/controller/joints``  measured joint state for robot_state_publisher
  ``/finger/viz/image``          optional offscreen render (mode=image)
  ``/finger/pose/plan/status``   JSON progress and terminal result
"""
from __future__ import annotations

from collections import deque
import json
from math import degrees, isfinite, isnan, radians
from pathlib import Path
import time

import mujoco
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger

from .kinematics import build_model_xml

NAMES = ["J1", "J2", "J3", "J4"]
NS = 1_000_000_000
ESTIMATE_AGE_NS = 650_000_000
AXIS_TIMEOUT = 65.0
TOLERANCE_DEG = 0.5


class PosePlanner(Node):
    def __init__(self):
        super().__init__("pose_planner")
        self.declare_parameter(
            "manifest", "/ws/simulation/models/manifest.json")
        self.declare_parameter("mode", "headless")  # headless | image | window
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("imu_chain", False)
        self.declare_parameter("coordinated", False)
        self.declare_parameter("width", 960)
        self.declare_parameter("height", 720)
        p = lambda name: self.get_parameter(name).value
        self.manifest_path = Path(str(p("manifest")))
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.model = mujoco.MjModel.from_xml_string(
            build_model_xml(self.manifest, int(p("width")), int(p("height"))))
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.joint(name).qposadr[0] for name in NAMES]
        self.camera_name = self.manifest["camera"]["name"]
        self.mode = str(p("mode"))
        self.viewer = None
        self.renderer = None
        self.bridge = CvBridge()
        self.image_pub = None
        if self.mode == "image":
            try:
                self.renderer = mujoco.Renderer(
                    self.model, int(p("height")), int(p("width")))
                self.image_pub = self.create_publisher(Image, "/finger/viz/image", 2)
            except Exception as error:  # noqa: BLE001 - headless is a valid mode
                self.get_logger().warn(
                    f"offscreen renderer unavailable: {error}; running headless")
                self.mode = "headless"
        elif self.mode == "window":
            try:
                import mujoco.viewer as mujoco_viewer
                self.viewer = mujoco_viewer.launch_passive(self.model, self.data)
            except Exception as error:  # noqa: BLE001 - no display, keep relaying
                self.get_logger().warn(
                    f"window viewer unavailable: {error}; running headless")
                self.mode = "headless"
        elif self.mode != "headless":
            self.get_logger().warn(f"unknown mode {self.mode!r}; running headless")
            self.mode = "headless"

        self.estimates = {}
        self.plan_targets = None
        self.plan_label = ""
        self.plan_start = None
        self.queue = deque()
        self.axis = None
        self.coordinated_axes = []
        self.coordinated_active = False
        self.sent_at = 0.0
        self.seen_progress = False
        self.axis_target_deg = None
        self.finished = 0

        self.target_pub = self.create_publisher(
            Float64MultiArray, "/finger/pose/target", 1)
        self.stop_pub = self.create_publisher(Bool, "/finger/pose/stop", 1)
        self.status_pub = self.create_publisher(
            String, "/finger/pose/plan/status", 10)
        self.joint_pub = self.create_publisher(
            JointState, "/finger/controller/joints", 10)
        self.imu_chain = bool(p("imu_chain"))
        self.coordinated = bool(p("coordinated")) or self.imu_chain
        if self.imu_chain:
            self.create_subscription(JointState, "/finger/imu_chain/state", self.on_chain, 5)
        else:
            for name in NAMES:
                self.create_subscription(
                    JointState, f"/finger/{name.lower()}/estimate",
                    lambda msg, name=name: self.on_estimate(name, msg), 5)
        self.create_subscription(
            Float64MultiArray, "/finger/pose/plan", self.on_plan, 10)
        self.create_subscription(
            Float64MultiArray, "/finger/pose/relative", self.on_relative, 10)
        self.create_service(Trigger, "/finger/pose/home", self.on_home)
        self.create_subscription(
            String, "/finger/pose/status", self.on_pose_status, 10)
        self.create_timer(1.0 / max(1.0, float(p("rate_hz"))), self.publish_state)
        self.create_timer(0.1, self.tick)
        self.get_logger().info(
            f"pose planner up ({self.mode}); publish /finger/pose/plan or call "
            "/finger/pose/home")

    # ------------------------------------------------------------- estimates
    def on_chain(self, msg):
        # One synchronized snapshot: never combine a moving parent with an
        # older child. Invalid samples invalidate the planner immediately.
        if msg.name != NAMES or len(msg.position) != 4:
            return
        if not all(map(isfinite, msg.position)):
            self.estimates.clear()
            return
        stamp = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
        if self.estimates and stamp < self.estimates[NAMES[0]][0]:
            return
        for i, (name, q) in enumerate(zip(NAMES, msg.position)):
            self.estimates[name] = (stamp, q)
            self.data.qpos[self.qadr[i]] = -q  # bench FWD is negative CAD rotation
        mujoco.mj_forward(self.model, self.data)
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

    def on_estimate(self, name, msg):
        if len(msg.name) != 1 or msg.name[0] != name or len(msg.position) != 1:
            return
        value = float(msg.position[0])
        if not isfinite(value):
            return
        stamp = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
        last = self.estimates.get(name)
        if last is None or stamp >= last[0]:
            self.estimates[name] = (stamp, value)
            if not getattr(self, "_estimate_logged", False):
                self._estimate_logged = True
                self.get_logger().info(f"received first estimate {name}={value:.3f} rad")
            index = NAMES.index(name)
            self.data.qpos[self.qadr[index]] = value
            mujoco.mj_forward(self.model, self.data)
            if self.viewer is not None and self.viewer.is_running():
                self.viewer.sync()

    def measured(self):
        """Fresh angles in radians, or None when any axis is stale/missing."""
        now = time.time_ns()
        values = []
        for name in NAMES:
            row = self.estimates.get(name)
            if row is None or not (-50_000_000 <= now - row[0] <= ESTIMATE_AGE_NS):
                return None
            values.append(row[1])
        return values

    def measured_deg(self):
        values = self.measured()
        return None if values is None else [degrees(v) for v in values]

    def publish_state(self):
        values = self.measured()
        if values is None:
            return
        latest = max(row[0] for row in self.estimates.values())
        model_angles = [-q for q in values] if self.imu_chain else values
        msg = JointState(name=list(NAMES), position=model_angles)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(latest, NS)
        msg.header.frame_id = "base"
        self.joint_pub.publish(msg)
        if self.renderer is not None:
            self.renderer.update_scene(self.data, camera=self.camera_name)
            frame = self.renderer.render().copy()
            image = self.bridge.cv2_to_imgmsg(frame, encoding="rgb8")
            image.header.stamp = msg.header.stamp
            image.header.frame_id = "camera_optical_frame"
            self.image_pub.publish(image)

    # --------------------------------------------------------------- commands
    def on_home(self, request, response):
        ok, message = self.start_plan([0.0] * len(NAMES), "home")
        response.success = bool(ok)
        response.message = message
        return response

    def on_plan(self, msg):
        values = list(msg.data)
        if len(values) != len(NAMES) or not all(
                isnan(v) or isfinite(v) for v in values):
            self.report("rejected",
                        "plan needs four finite degrees or NaN to skip an axis")
            return
        self.start_plan(values, "plan")

    def on_relative(self, msg):
        values = list(msg.data)
        if len(values) != len(NAMES) or not all(
                isnan(v) or isfinite(v) for v in values):
            self.report("rejected",
                        "relative command needs four finite degrees or NaN")
            return
        current = self.measured_deg()
        if current is None:
            self.report("rejected", "relative command needs four fresh estimates")
            return
        target = [q + d if isfinite(d) else float("nan")
                  for q, d in zip(current, values)]
        self.start_plan(target, "relative")

    def start_plan(self, targets, label):
        if self.axis is not None or self.queue or self.coordinated_active:
            self.report("rejected", f"planner busy with {self.plan_label}")
            return False, f"planner busy with {self.plan_label}"
        current = self.measured_deg()
        if current is None:
            self.report("rejected", "plan needs four fresh joint estimates")
            return False, "missing fresh joint estimates"
        self.plan_targets = list(targets)
        self.plan_label = str(label)
        self.plan_start = current
        self.finished = 0
        finite_axes = [index for index, target in enumerate(targets) if isfinite(target)]
        if not finite_axes:
            self.report("reached", "no finite axes requested")
            self.plan_targets = None
            return True, "no finite axes requested"
        if self.coordinated:
            pending = [i for i in finite_axes if abs(targets[i] - current[i]) > TOLERANCE_DEG]
            if not pending:
                self.finished = len(finite_axes)
                self.report("reached", "all requested axes reached")
                self.plan_targets = None
                return True, "already at target"
            self.coordinated_axes = list(finite_axes)
            self.coordinated_active = True
            self.sent_at = time.monotonic()
            self.seen_progress = False
            command = [float(t) if isfinite(t) else float("nan") for t in targets]
            self.target_pub.publish(Float64MultiArray(data=command))
            summary = " ".join(f"{NAMES[i]}={targets[i]:+.1f}°" for i in finite_axes)
            self.report("planning", "dispatching all requested axes simultaneously")
            self.report("dispatched", f"coordinated {summary}")
            return True, "started"
        self.queue = deque(finite_axes)
        self.report("planning", "dispatching axes in J1..J4 order")
        self.advance()
        return True, "started"

    def advance(self):
        while self.queue:
            index = self.queue.popleft()
            current = self.measured_deg()
            if current is None:
                self.abort("joint estimates became stale before dispatch")
                return
            target = self.plan_targets[index]
            if abs(target - current[index]) <= TOLERANCE_DEG:
                self.finished += 1
                continue
            self.axis = index
            self.axis_target_deg = target
            self.sent_at = time.monotonic()
            self.seen_progress = False
            command = [float("nan")] * len(NAMES)
            command[index] = target
            self.target_pub.publish(Float64MultiArray(data=command))
            self.report("dispatched",
                        f"{NAMES[index]} target {target:+.2f}° "
                        f"from {current[index]:+.2f}°")
            return
        self.report("reached", "all requested axes reached")
        self.plan_targets = None
        self.axis_target_deg = None

    def on_pose_status(self, msg):
        if self.axis is None and not self.coordinated_active:
            return
        try:
            record = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(record, dict):
            return
        if self.coordinated_active:
            if not self.matches_coordinated(record):
                return
            state = record.get("state")
            if state in ("accepted", "arming", "tracking"):
                self.seen_progress = True
                return
            if state == "reached":
                self.finished = len(self.coordinated_axes)
                self.coordinated_active = False
                self.coordinated_axes = []
                self.report("reached", "all requested axes reached")
                self.plan_targets = None
                return
            if state in ("rejected", "interrupted", "incomplete", "released",
                         "stop_requested", "stop_unconfirmed", "stopped"):
                self.abort(f"coordinated {state}: {record.get('message', '')}")
            return
        if not self.matches_axis(record):
            return
        state = record.get("state")
        if state in ("accepted", "arming", "tracking"):
            self.seen_progress = True
            return
        if state == "reached":
            self.finished += 1
            self.get_logger().info(
                f"{NAMES[self.axis]} reached {self.axis_target_deg:+.2f}°")
            self.axis = None
            self.axis_target_deg = None
            self.advance()
            return
        if state in ("rejected", "interrupted", "incomplete", "released",
                     "stop_requested", "stop_unconfirmed", "stopped"):
            self.abort(f"{NAMES[self.axis]} {state}: {record.get('message', '')}")

    def matches_coordinated(self, record):
        targets = record.get("target_deg")
        if (not isinstance(targets, list) or len(targets) != len(NAMES)
                or self.plan_targets is None):
            return False
        for idx in range(len(NAMES)):
            want = self.plan_targets[idx]
            got = targets[idx]
            if not isfinite(want):
                if got is not None:
                    return False
                continue
            if got is None:
                return False
            try:
                if abs(float(got) - float(want)) >= 1e-6:
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def matches_axis(self, record):
        targets = record.get("target_deg")
        if not isinstance(targets, list) or len(targets) != len(NAMES):
            return False
        value = targets[self.axis]
        if value is None:
            return False
        try:
            return abs(float(value) - float(self.axis_target_deg)) < 1e-6
        except (TypeError, ValueError):
            return False

    def tick(self):
        if self.axis is None and not self.coordinated_active:
            return
        if time.monotonic() - self.sent_at <= AXIS_TIMEOUT:
            return
        self.stop_pub.publish(Bool(data=True))
        label = "coordinated move" if self.coordinated_active else NAMES[self.axis]
        self.abort(f"{label} timed out after {AXIS_TIMEOUT:g} s")

    def abort(self, message):
        self.get_logger().warn(f"pose plan aborted: {message}")
        self.stop_pub.publish(Bool(data=True))
        self.axis = None
        self.axis_target_deg = None
        self.coordinated_active = False
        self.coordinated_axes = []
        self.queue.clear()
        self.report("aborted", message)
        self.plan_targets = None

    def report(self, state, message=""):
        current = self.measured_deg()
        record = {
            "state": state,
            "message": message,
            "label": self.plan_label,
            "target_deg": None if self.plan_targets is None else [
                None if not isfinite(v) else float(v) for v in self.plan_targets],
            "current_deg": None if current is None else [
                float(v) for v in current],
            "axis": ("ALL" if self.coordinated_active
                     else (None if self.axis is None else NAMES[self.axis])),
            "remaining": [NAMES[i] for i in self.queue],
            "finished": self.finished,
        }
        self.status_pub.publish(String(data=json.dumps(record, allow_nan=False)))
        text = f"pose plan {state}: {message}" if message else f"pose plan {state}"
        self.get_logger().info(text)


def main(argv=None):
    rclpy.init(args=argv)
    node = PosePlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.viewer is not None:
            node.viewer.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
