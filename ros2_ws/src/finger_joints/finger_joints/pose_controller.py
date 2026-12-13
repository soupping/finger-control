"""Dispatch one absolute joint pose and release it when all axes arrive."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import degrees, isfinite, isnan, radians
from pathlib import Path
import sys
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from std_srvs.srv import Trigger

NAMES = ["J1", "J2", "J3", "J4"]
NS = 1_000_000_000
MOVE_TIMEOUT = 60.
STOP_TIMEOUT = 2.
ARM_TIMEOUT = 3.
ESTIMATE_AGE_NS = 650_000_000
NAN = float("nan")
TERMINAL_STATES = frozenset({"rejected", "reached", "interrupted", "incomplete", "released"})
DISPATCHED_STATES = frozenset({"accepted", "tracking", "reached", "interrupted", "incomplete"})


@dataclass
class Move:
    setpoints: JointState
    goal_deg: list[float]
    start_deg: list[float | None]
    delta_deg: list[float | None]
    deadline: float
    streaming: bool = False


class PoseController(Node):
    def __init__(self, travel, joint_names=NAMES, *, coordinated=False):
        super().__init__("pose_controller")
        self.travel = travel
        self.joint_names = list(joint_names)
        self.coordinated = bool(coordinated)
        self.active = None
        self.last_id = 0
        self.results = {}
        self.blocked = {}
        self.estimates = {}
        self.flags = {}
        self.pending_stop = None
        self.pending_arm = None
        self.setpoints = self.create_publisher(JointState, "/finger/pose/setpoint", 1)
        self.state_pub = self.create_publisher(JointState, "/finger/pose/state", 5)
        self.arm_pub = self.create_publisher(
            Bool, "/finger/arm",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE))
        self.status_pub = self.create_publisher(String, "/finger/pose/status", 10)
        self.result_pub = self.create_publisher(
            String, "/finger/pose/result",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.release_pubs = [self.create_publisher(Float64, f"/finger/{name.lower()}/target_deg", 1)
                             for name in NAMES]
        self.stop_client = self.create_client(Trigger, "/finger/stop")
        for name in NAMES:
            topic = f"/finger/{name.lower()}"
            self.create_subscription(String, topic + "/target_status",
                                     lambda msg, name=name: self.on_joint_status(name, msg), 10)
            self.create_subscription(JointState, topic + "/estimate",
                                     lambda msg, name=name: self.on_estimate(name, msg), 5)
        for key in ("armed", "fault"):
            self.create_subscription(Bool, f"/finger/motors/{key}",
                                     lambda msg, key=key: self.on_flag(key, msg), qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, "/finger/pose/target", self.on_target, 10)
        self.create_subscription(Float64MultiArray, "/finger/pose/stream", self.on_stream, 10)
        self.create_subscription(Bool, "/finger/pose/stop", self.on_stop, 10)
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(.05, self.tick, clock=steady)
        self.create_timer(.25, self.publish_progress, clock=steady)

    def on_estimate(self, name, msg):
        if msg.name == [name] and len(msg.position) == 1 and isfinite(msg.position[0]):
            stamp = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
            last = self.estimates.get(name)
            if last is None or stamp >= last[0]:
                self.estimates[name] = (stamp, msg.position[0])
        else:
            self.estimates.pop(name, None)

    def measured_joints(self):
        now = time.time_ns()
        return [row if (row := self.estimates.get(name)) is not None
                and -50_000_000 <= now - row[0] <= ESTIMATE_AGE_NS else None for name in NAMES]

    def publish_state(self):
        rows = self.measured_joints()
        angles = [row[1] if row is not None else NAN for row in rows]
        stamp = min((row[0] for row in rows if row is not None), default=time.time_ns())
        state = JointState(name=self.joint_names, position=angles)
        state.header.stamp.sec, state.header.stamp.nanosec = divmod(stamp, NS)
        state.header.frame_id = "base"
        self.state_pub.publish(state)

    def plan(self, values):
        rows = self.measured_joints()
        for name, target, row in zip(self.joint_names, values, rows):
            if isfinite(target) and row is None:
                return None, f"{name} has no fresh angle estimate"
        start = [degrees(row[1]) if row is not None else None for row in rows]
        delta = [target - q if isfinite(target) else None for target, q in zip(values, start)]
        return (start, delta), None

    def on_flag(self, key, msg):
        self.flags[key] = (time.monotonic(), msg.data)
        if key == "fault" and msg.data:
            self.cancel_arm("motor fault is latched")
        if self.active is not None and ((key == "armed" and not msg.data) or (key == "fault" and msg.data)):
            self.finish("interrupted", "motor disarmed or faulted")

    def flag_is(self, key, expected):
        row = self.flags.get(key)
        return row is not None and row[1] == expected and time.monotonic() - row[0] <= 2.

    def motion_enabled(self):
        return self.flag_is("armed", True) and self.flag_is("fault", False)

    def cancel_arm(self, message):
        pending = self.pending_arm
        if pending is not None:
            self.pending_arm = None
            self.report("rejected", message, goal=pending["values"], dispatched=False)

    def on_target(self, msg):
        self._handle_pose_command(list(msg.data), streaming=False)

    def on_stream(self, msg):
        if not self.coordinated:
            self.report("rejected", "streaming requires coordinated mode")
            return
        self._handle_pose_command(list(msg.data), streaming=True)

    def _handle_pose_command(self, values, *, streaming):
        if len(values) != len(NAMES) or not all(isnan(v) or isfinite(v) for v in values):
            self.report("rejected", "requires four finite absolute angles in degrees, or NaN to skip an axis")
            return
        if not any(map(isfinite, values)):
            self.finish("released", "pose released", goal=values)
            return
        if self.pending_stop is not None:
            self.report("rejected", "operator STOP is in progress", goal=values, dispatched=False)
            return
        if self.pending_arm is not None:
            if streaming:
                return
            self.report("rejected", "motor arm request is already pending",
                        goal=values, dispatched=False)
            return
        if self.setpoints.get_subscription_count() != len(NAMES):
            self.report("rejected", "requires four joint controllers", goal=values, dispatched=False)
            return
        if (error := self.travel_error(values)) is not None:
            self.report("rejected", error, goal=values, dispatched=False)
            return
        plan, error = self.plan(values)
        if error is not None:
            self.report("rejected", error, goal=values, dispatched=False)
            return
        if not self.flag_is("fault", False):
            state = "latched" if (row := self.flags.get("fault")) is not None and row[1] else "stale"
            self.report("rejected", f"motor fault status is {state}", goal=values, dispatched=False)
            return
        if streaming and self.active is not None and self.active.streaming and self.flag_is("armed", True):
            start, delta = plan
            self.active.setpoints.position = [radians(v) for v in values]
            self.active.goal_deg = values
            self.active.start_deg = start
            self.active.delta_deg = delta
            self.active.deadline = time.monotonic() + MOVE_TIMEOUT
            self.results = {name: {"state": "skipped"} for name, v in zip(NAMES, values) if isnan(v)}
            self.setpoints.publish(self._build_setpoint())
            return
        if self.flag_is("armed", True):
            self.dispatch(values, plan, streaming=streaming)
            return
        if not self.flag_is("armed", False):
            self.report("rejected", "motor arm status is stale", goal=values, dispatched=False)
            return
        self.pending_arm = {
            "values": values,
            "deadline": time.monotonic() + ARM_TIMEOUT,
            "sent": None,
            "streaming": streaming,
        }
        self.report("arming", "arming the motors for the requested pose")

    def travel_error(self, values):
        for name, limits, value in zip(NAMES, self.travel, values):
            if isfinite(value) and (limits is None or not limits[0] <= value <= limits[1]):
                return f"{name} target {value:+.1f}° outside configured travel {limits}"
        return None

    def _current_axis(self):
        for name in self.joint_names:
            if name not in self.results:
                return name
        return None

    def _build_setpoint(self):
        if self.coordinated:
            position = [
                value if name not in self.results else NAN
                for name, value in zip(self.joint_names, self.active.setpoints.position)
            ]
        else:
            current = self._current_axis()
            position = [
                value if name == current else NAN
                for name, value in zip(self.joint_names, self.active.setpoints.position)
            ]
        msg = JointState(name=self.joint_names, position=position)
        msg.header.frame_id = "stream" if self.active.streaming else ""
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(self.last_id, NS)
        return msg

    def dispatch(self, values, plan, *, streaming=False):
        start, delta = plan
        self.last_id = max(time.time_ns(), self.last_id + 1)
        targets = JointState(name=self.joint_names, position=[radians(v) for v in values])
        targets.header.stamp.sec, targets.header.stamp.nanosec = divmod(self.last_id, NS)
        self.active = Move(targets, values, start, delta, time.monotonic() + MOVE_TIMEOUT, streaming=streaming)
        self.results = {name: {"state": "skipped"} for name, v in zip(NAMES, values) if isnan(v)}
        self.setpoints.publish(self._build_setpoint())
        self.report("accepted")

    def poll_arm(self):
        pending = self.pending_arm
        if pending is None:
            return
        now = time.monotonic()
        if now >= pending["deadline"]:
            message = self.arm_timeout_message(pending)
            self.pending_arm = None
            self.report("rejected", message, goal=pending["values"], dispatched=False)
            return
        fault = self.flags.get("fault")
        if fault is not None and fault[1]:
            self.cancel_arm("motor fault is latched")
            return
        healthy = self.flag_is("fault", False) and (
            self.flag_is("armed", True) or self.flag_is("armed", False))
        ready = healthy and self.setpoints.get_subscription_count() == len(NAMES)
        if pending["sent"] is None:
            # Discovery and sensor freshness can change while queued.
            if not ready or self.plan(pending["values"])[1] is not None:
                return
            if self.flag_is("armed", True):
                # An external arm landed first; use it instead of republishing.
                self.complete_arm(pending)
            elif self.arm_pub.get_subscription_count() >= 1:
                pending["sent"] = now
                # One bounded request per pose; a refusal or fault waits for a
                # new operator goal rather than republishing true.
                self.arm_pub.publish(Bool(data=True))
            return
        armed = self.flags.get("armed")
        if (armed is None or not armed[1] or armed[0] <= pending["sent"]
                or not self.motion_enabled()
                or self.setpoints.get_subscription_count() != len(NAMES)):
            return
        self.complete_arm(pending)

    def arm_timeout_message(self, pending):
        reason = f"arm request timed out after {ARM_TIMEOUT:g} s"
        if pending["sent"] is not None:
            return reason + "; the arm request was sent but no armed confirmation arrived"
        if self.arm_pub.get_subscription_count() < 1:
            return reason + "; no /finger/arm subscriber, so no arm request was sent"
        if not self.flag_is("fault", False):
            row = self.flags.get("fault")
            state = "missing" if row is None else "stale"
            return reason + f"; fault=false feedback is {state}, so no arm request was sent"
        if not (self.flag_is("armed", True) or self.flag_is("armed", False)):
            row = self.flags.get("armed")
            state = "missing" if row is None else "stale"
            return reason + f"; armed feedback is {state}, so no arm request was sent"
        count = self.setpoints.get_subscription_count()
        if count != len(NAMES):
            return reason + f"; only {count}/{len(NAMES)} joint controllers are subscribed"
        return reason + "; the arm request could not be sent"

    def complete_arm(self, pending):
        if (error := self.travel_error(pending["values"])) is not None:
            self.pending_arm = None
            self.report("rejected", error, goal=pending["values"], dispatched=False)
            return
        plan, error = self.plan(pending["values"])
        if error is not None:
            self.cancel_arm(error)
            return
        self.pending_arm = None
        self.dispatch(pending["values"], plan, streaming=bool(pending.get("streaming", False)))

    def on_joint_status(self, name, msg):
        if self.active is None:
            return
        try:
            result = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(result, dict) or result.get("command_id") != self.last_id:
            return
        state = result.get("state")
        if name in self.results:
            return
        if state == "blocked":
            reason = result.get("message", "")
            estimate = result.get("estimate_deg")
            previous = self.blocked.get(name)
            if previous != {"reason": reason, "estimate_deg": estimate}:
                self.blocked[name] = {"reason": reason, "estimate_deg": estimate}
                self.get_logger().info(
                    f"pose axis {name} blocked for command {self.last_id}: {reason or 'no reason given'}")
            return
        if state == "resumed":
            if self.blocked.pop(name, None) is not None:
                self.get_logger().info(f"pose axis {name} resumed for command {self.last_id}")
            return
        if state != "reached":
            return
        self.blocked.pop(name, None)
        self.results[name] = {"state": "reached", "estimate_deg": result.get("estimate_deg")}
        if len(self.results) == len(NAMES):
            self.finish("reached", "all requested axes reached; motor output released")
        else:
            self.setpoints.publish(self._build_setpoint())

    def tick(self):
        self.publish_state()
        if self.pending_stop is not None:
            self.poll_stop()
        if self.pending_arm is not None:
            self.poll_arm()
        if self.active is None:
            return
        move = self.active
        if not self.motion_enabled():
            self.finish("interrupted", "arm or fault feedback unavailable")
        elif time.monotonic() >= move.deadline:
            self.finish("incomplete", "timeout waiting for the remaining axes")
        else:
            # Renew only the currently active axis in J1->J4 sequential order.
            self.setpoints.publish(self._build_setpoint())

    def finish(self, state, message, goal=None):
        self.report(state, message, goal=goal, dispatched=self.active is not None)
        self.pending_arm = None
        self.active = None
        self.results = {}
        self.blocked = {}
        self.publish_release()

    def publish_release(self):
        self.last_id = max(time.time_ns(), self.last_id + 1)
        release = JointState(name=NAMES, position=[NAN] * len(NAMES))
        release.header.stamp.sec, release.header.stamp.nanosec = divmod(self.last_id, NS)
        self.setpoints.publish(release)

    def on_stop(self, msg):
        # Only an explicit operator STOP is forwarded to firmware.
        if not msg.data:
            return
        self.cancel_arm("arming cancelled by operator stop")
        if self.active is not None:
            self.report("interrupted", "operator stop released the pose", dispatched=True)
        self.active = None
        self.results = {}
        self.blocked = {}
        self.publish_release()
        for pub in self.release_pubs:
            pub.publish(Float64(data=NAN))
        if self.pending_stop is not None:
            return
        if not self.stop_client.service_is_ready():
            self.report("stop_unconfirmed", "firmware STOP service unavailable")
            return
        future = self.stop_client.call_async(Trigger.Request())
        self.pending_stop = (future, time.monotonic() + STOP_TIMEOUT)
        self.report("stop_requested", "operator stop")

    def poll_stop(self):
        future, deadline = self.pending_stop
        if not future.done() and time.monotonic() < deadline:
            return
        self.pending_stop = None
        if not future.done():
            self.stop_client.remove_pending_request(future)
            self.report("stop_unconfirmed", "firmware STOP timed out")
            return
        try:
            response = future.result()
        except Exception as exc:
            self.report("stop_unconfirmed", str(exc))
            return
        self.report("stopped" if response.success else "stop_unconfirmed", response.message)

    def publish_progress(self):
        if self.active is not None:
            self.report("tracking")

    def report(self, state, message="", goal=None, dispatched=None):
        terminal = state in TERMINAL_STATES
        if dispatched is None:
            dispatched = state in DISPATCHED_STATES and self.active is not None
        move = self.active
        if goal is not None:
            targets = list(goal)
        elif move is not None and (dispatched or state in DISPATCHED_STATES):
            targets = move.goal_deg
        else:
            targets = None
        record = {"state": state, "message": message, "target_deg": None, "results": {}}
        if targets is not None:
            record["target_deg"] = [v if isfinite(v) else None for v in targets]
            if move is not None and list(targets) == list(move.goal_deg):
                record["start_deg"] = move.start_deg
                record["delta_deg"] = move.delta_deg
        if dispatched:
            record["command_id"] = self.last_id
        rows = self.measured_joints()
        for name, target, row in zip(self.joint_names, targets or [None] * len(NAMES), rows):
            angle = degrees(row[1]) if row is not None else None
            if target is None or isnan(target):
                record["results"][name] = {"state": "skipped"}
                continue
            if dispatched and name in self.results:
                entry = dict(self.results[name])
                estimate = entry.get("estimate_deg")
            elif dispatched and name in self.blocked:
                blocked = self.blocked[name]
                estimate = blocked.get("estimate_deg")
                if not isinstance(estimate, (int, float)) or not isfinite(estimate):
                    estimate = angle
                entry = {"state": "blocked", "reason": str(blocked.get("reason") or "")}
            elif not dispatched:
                entry = {"state": "not_dispatched"}
                estimate = angle
            elif terminal:
                reason = ("no fresh estimate at the terminal state" if angle is None
                          else f"no matching reached status for command {self.last_id}")
                entry = {"state": "not_reached", "reason": reason}
                estimate = angle
            elif angle is not None:
                entry = {"state": "tracking"}
                estimate = angle
            else:
                record["results"][name] = {"state": "awaiting_feedback"}
                continue
            if estimate is not None and isinstance(estimate, (int, float)) and isfinite(estimate):
                estimate = float(estimate)
                entry["estimate_deg"] = estimate
                entry["error_deg"] = float(target) - estimate
            record["results"][name] = entry
        payload = json.dumps(record, allow_nan=False)
        self.status_pub.publish(String(data=payload))
        if terminal:
            self.result_pub.publish(String(data=json.dumps(
                dict(record, dispatched=bool(dispatched)), allow_nan=False)))
        if state != "tracking":
            text = f"pose {state}: {message}" if message else f"pose {state}"
            problems = [f"{name} {entry['state']} ({entry['reason']})"
                        for name, entry in record["results"].items()
                        if entry["state"] in ("blocked", "not_reached") and entry.get("reason")]
            if problems:
                text += "; not reached: " + "; ".join(problems)
            self.get_logger().info(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, help="simplified CAD model manifest")
    p.add_argument("--travel-deg", nargs=3, action="append", default=[], metavar=("JOINT", "LOW", "HIGH"))
    p.add_argument("--coordinated", action="store_true",
                   help="dispatch all finite axes simultaneously instead of J1..J4 sequentially")
    args = p.parse_args(remove_ros_args(args=sys.argv)[1:])
    travel = [None] * len(NAMES)
    for joint, low, high in args.travel_deg:
        try:
            j, lo, hi = int(joint), float(low), float(high)
        except ValueError:
            p.error("--travel-deg needs a joint number and numeric endpoints")
        if not 1 <= j <= len(NAMES) or travel[j - 1] is not None or not (-170 < lo <= 0 <= hi < 170 and lo < hi):
            p.error("--travel-deg needs a unique joint 1..4 and an increasing interval containing zero")
        travel[j - 1] = (lo, hi)
    joint_names = NAMES
    if args.manifest is not None:
        from .pose_model import load_joint_names
        try:
            joint_names = load_joint_names(args.manifest)
        except (OSError, ValueError) as exc:
            p.error(f"cannot load joint manifest: {exc}")
        if list(joint_names) != NAMES:
            p.error(f"joint manifest must list {', '.join(NAMES)} in order")
    rclpy.init()
    node = PoseController(travel, joint_names=joint_names, coordinated=args.coordinated)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
