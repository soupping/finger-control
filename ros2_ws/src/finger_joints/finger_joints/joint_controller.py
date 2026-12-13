"""Control one joint from synchronized pure-IMU chain feedback."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
from math import copysign, degrees, isfinite, isnan, pi, radians
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String

MOTORS = "/finger/motors"
JOINTS = ["J1", "J2", "J3", "J4"]
NS = 1_000_000_000
TOLERANCE = radians(2.5)
ESTIMATE_PERIOD = .02
COMMAND_PERIOD = .05
PID_COMMAND_PERIOD = .02
POSE_LEASE = .35  # seconds; coordinated setpoints must be renewed by the pose node
SEGMENT_NS = 400_000_000
SEGMENT_ANGLE = radians(10)
COAST_S = .12  # J4 travelled ~4 degrees after release at ~33 deg/s.
PID_COAST_CUTOFF = .08
PID_SETTLE_NS = 80_000_000
NAN = float("nan")
CHAIN_TOPIC = "/finger/imu_chain/state"
CHAIN_FUTURE_NS = 50_000_000
CHAIN_STALE_NS = 120_000_000
CHAIN_REST_RATE = radians(1)
CHAIN_SETTLE_NS = 300_000_000

GATE_MESSAGES = {
    "motor_state": "motor state is stale or missing",
    "segment": "IMU segment complete; waiting for stationary observations",
    "travel_margin": "no verified travel margin remains",
    "settling": "waiting for motion to settle before confirming arrival",
    "chain_stale": "inertial chain state is stale or missing",
    "chain_nan": "inertial chain state is unavailable for this axis",
}


def wrap(q):
    return (q + pi) % (2 * pi) - pi


def stamp_ns(msg):
    return msg.header.stamp.sec * NS + msg.header.stamp.nanosec


def inertial_calibration(zero, joint):
    """Motor polarity from a zero reference."""
    if joint not in (1, 2, 3, 4):
        raise ValueError("joint must be J1, J2, J3 or J4")
    default = -1 if joint in (1, 2) else 1
    sign = zero.get("motor_sign", default)
    if sign not in (-1, 1):
        raise ValueError(f"J{joint} motor_sign must be -1 or +1")
    return SimpleNamespace(joint=joint, motor_sign=sign)


@dataclass(frozen=True)
class PidGains:
    """Per-joint continuous PID gains in joint-space radians / [-1, 1] effort."""

    kp: float = 2.4
    ki: float = 0.40
    kd: float = 0.32
    i_zone_rad: float = radians(15.0)
    i_max: float = 0.25
    u_min: float = 0.35
    stop_rate_rad_s: float = radians(4.0)
    settle_ns: int = PID_SETTLE_NS


class PidRegulator:
    """Anti-windup PID with velocity-on-measurement and early-coast release."""

    def __init__(self, gains: PidGains | None = None):
        self.gains = gains or PidGains()
        self.integral = 0.0
        self.last_stamp_ns: int | None = None

    def reset(self) -> None:
        self.integral = 0.0
        self.last_stamp_ns = None

    def step(self, error: float, rate: float, now_ns: int, tolerance: float) -> float:
        """Compute normalized joint-space effort in [-1.0, +1.0] (0.0 = coast)."""
        g = self.gains
        if self.last_stamp_ns is None or now_ns <= self.last_stamp_ns:
            dt = PID_COMMAND_PERIOD
        else:
            dt = min(0.1, max(0.002, (now_ns - self.last_stamp_ns) / NS))
        self.last_stamp_ns = now_ns

        if abs(error) <= tolerance:
            self.integral *= 0.8
            return 0.0

        p_term = g.kp * error
        d_term = -g.kd * rate
        u_pd = p_term + self.integral + d_term

        if abs(error) <= g.i_zone_rad:
            saturated_same = (u_pd >= 1.0 and error > 0.0) or (u_pd <= -1.0 and error < 0.0)
            if not saturated_same:
                self.integral = max(-g.i_max, min(g.i_max, self.integral + g.ki * error * dt))
        else:
            self.integral = 0.0

        u_raw = p_term + self.integral + d_term
        # Never reverse-plug while approaching the target inside braking distance:
        # release and let inertia coast into the deadband smoothly.
        if u_raw * error <= 0.0:
            return 0.0
        if abs(u_raw) < PID_COAST_CUTOFF and abs(rate) > g.stop_rate_rad_s:
            return 0.0

        mag = min(1.0, max(g.u_min, abs(u_raw)))
        return copysign(mag, error)


class JointController(Node):
    def __init__(self, cal, travel, tolerance=TOLERANCE, imu_chain=True,
                 control_mode="pid", pid_gains=None):
        if control_mode not in ("segment", "pid"):
            raise ValueError(f"control_mode must be 'segment' or 'pid', got {control_mode!r}")
        self.joint = cal.joint
        self.tolerance = tolerance
        self.name = f"J{self.joint}"
        super().__init__(f"j{self.joint}_controller")
        self.imu_chain = bool(imu_chain)
        self.control_mode = control_mode
        self.pid = PidRegulator(pid_gains)
        self.pid_settled_since = None
        self.streaming = False
        self.travel = travel
        self.target_rad = None
        self.pose_deadline = None
        self.pose_id = 0
        self.direct_deadline = 0.
        self.driving = False
        self.segment = None
        self.blocked = None  # (command_id, gate) of the active goal's motion block
        self.cal = cal
        self.chain = None
        self.chain_rest_since = None
        self.state = deque(maxlen=80)
        self.flags = {}
        self.last_diagnostic = 0
        self.feedback = None

        topic = f"/finger/{self.name.lower()}"
        self.out = self.create_publisher(JointState, topic + "/estimate", 5)
        self.diagnostics = self.create_publisher(DiagnosticArray, topic + "/diagnostics", 5)
        self.result = self.create_publisher(String, topic + "/target_status", 10)
        self.motor = (self.create_publisher(Float64, f"/finger/motor/{self.name}", 1)
                      if self.travel is not None else None)
        self.create_subscription(Float64, topic + "/target_deg", self.on_target, 10)
        self.create_subscription(JointState, "/finger/pose/setpoint", self.on_pose_target, 1)
        self.create_subscription(JointState, CHAIN_TOPIC, self.on_chain_state, 5)
        self.create_subscription(JointState, MOTORS + "/state", self.on_state, qos_profile_sensor_data)
        if self.motor is not None:
            for key in ("armed", "fault"):
                self.create_subscription(Bool, MOTORS + "/" + key,
                                         lambda msg, key=key: self.on_flag(key, msg),
                                         qos_profile_sensor_data)
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(ESTIMATE_PERIOD, self.tick, clock=steady)
        if self.motor is not None:
            period = PID_COMMAND_PERIOD if self.control_mode == "pid" else COMMAND_PERIOD
            self.create_timer(period, self.control, clock=steady)

    def on_state(self, msg):
        stamp, now = stamp_ns(msg), time.time_ns()
        if (0 < stamp and msg.name == JOINTS and len(msg.position) == 4
                and all(map(isfinite, msg.position)) and (not self.state or stamp > self.state[-1][0])):
            self.state.append((stamp, now, tuple(msg.position)))

    def on_chain_state(self, msg):
        """Keep this axis from the synchronized inertial chain sample."""
        if (msg.name != JOINTS or len(msg.position) != len(JOINTS)
                or len(msg.velocity) != len(JOINTS)):
            return
        stamp = stamp_ns(msg)
        now = time.time_ns()
        if not 0 < stamp <= now + .05 * NS:
            return
        if self.chain is not None and stamp <= self.chain[0]:
            return
        previous = None if self.chain is None else self.chain[0]
        angle, rate = msg.position[self.joint - 1], msg.velocity[self.joint - 1]
        self.chain = (stamp, angle, rate)
        if not (isfinite(angle) and isfinite(rate) and abs(rate) <= CHAIN_REST_RATE):
            self.chain_rest_since = None
        elif (previous is None or stamp - previous > CHAIN_STALE_NS
              or self.chain_rest_since is None):
            self.chain_rest_since = stamp

    def on_target(self, msg):
        if (self.pose_deadline is not None and self.pose_deadline > time.monotonic()
                and not isnan(msg.data)):
            self.status("rejected", msg.data if isfinite(msg.data) else None, "pose command active")
            return
        self.set_target(msg.data, leased=False)

    def on_pose_target(self, msg):
        command = stamp_ns(msg)
        if command < self.pose_id or command <= 0 or msg.name != JOINTS or len(msg.position) != len(JOINTS):
            return
        target = msg.position[self.joint - 1]
        streaming = msg.header.frame_id == "stream"
        if command == self.pose_id:
            if self.pose_deadline is not None and isfinite(target):
                self.pose_deadline = time.monotonic() + POSE_LEASE
                if self.control_mode == "pid" and streaming:
                    self.streaming = True
                    if (self.travel is not None and isfinite(target)
                            and self.travel[0] <= target <= self.travel[1]):
                        self.target_rad = target
                        self.pid_settled_since = None
                return
            if self.pose_deadline is None and isnan(target):
                return
        # A newly armed controller can receive the pose before its arm status.
        if isfinite(target) and self.travel is not None and not self.motion_enabled():
            return
        self.pose_id = command
        self.set_target(degrees(target), leased=True, streaming=streaming)

    def set_target(self, target, *, leased, streaming=False):
        if isnan(target):
            was_active = self.target_rad is not None
            self.pose_deadline = None
            self.target_rad = None
            self.streaming = False
            self.pid_settled_since = None
            self.pid.reset()
            self.blocked = None
            self.release()
            if not leased or was_active:
                self.status("held", None, "axis released")
            return
        if self.travel is None:
            reason = "controller is read-only without independently verified travel"
        elif not isfinite(target) or not self.travel[0] <= radians(target) <= self.travel[1]:
            reason = "target is outside verified mechanical travel"
        elif not self.motion_enabled():
            reason = "motor is not armed or its status is stale"
        else:
            continuous_update = (
                self.control_mode == "pid"
                and leased
                and streaming
                and self.target_rad is not None
            )
            self.pose_deadline = time.monotonic() + POSE_LEASE if leased else None
            self.direct_deadline = time.monotonic() + 20. if not leased else 0.
            self.streaming = bool(streaming and leased)
            self.pid_settled_since = None
            if not continuous_update:
                self.release()
                self.pid.reset()
            self.target_rad = radians(target)
            self.blocked = None
            if not continuous_update:
                self.status("accepted", target)
            return
        self.status("rejected", target if isfinite(target) else None, reason)

    def status(self, state, target, message="", *, command_id=None, estimate=None):
        result = {"joint": self.name, "state": state, "target_deg": target, "message": message}
        if state == "reached":
            result.update(command_id=command_id, estimate_deg=degrees(estimate))
        elif state in ("blocked", "resumed"):
            result["command_id"] = command_id
            if estimate is not None and isfinite(estimate):
                result["estimate_deg"] = degrees(estimate)
        self.result.publish(String(data=json.dumps(result, allow_nan=False)))
        if state != "accepted":
            self.get_logger().info(json.dumps(result, allow_nan=False))

    def active_id(self):
        """Command ID of the current goal, matching the one reported on reached."""
        return self.pose_id if self.pose_deadline is not None else None

    def note_gate(self, gate, detail=None, *, estimate=None):
        """Report one motion-gate transition for the active goal; None clears it."""
        command_id = self.active_id()
        previous = self.blocked
        if gate is None:
            if previous is None:
                return
            self.blocked = None
            if previous[0] == command_id:
                self.status("resumed", self.target_deg(), "motion gate cleared",
                            command_id=command_id, estimate=estimate)
            return
        if previous == (command_id, gate):
            return
        self.blocked = (command_id, gate)
        message = GATE_MESSAGES[gate]
        if detail:
            message = f"{message}: {detail}"
        self.status("blocked", self.target_deg(), message,
                    command_id=command_id, estimate=estimate)

    def target_deg(self):
        return degrees(self.target_rad) if self.target_rad is not None else None

    def tick(self):
        now = time.time_ns()
        sample = self.chain
        fresh = (sample is not None
                 and -CHAIN_FUTURE_NS <= now - sample[0] <= CHAIN_STALE_NS)
        stamp = now if sample is None else sample[0]
        angle = sample[1] if fresh and isfinite(sample[1]) else NAN
        rate = sample[2] if fresh and isfinite(sample[2]) else NAN
        self.feedback = (stamp, angle, rate, "imu_chain")
        msg = JointState(name=[self.name], position=[angle], velocity=[rate])
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, NS)
        msg.header.frame_id = "base"
        self.out.publish(msg)
        if now - self.last_diagnostic >= NS // 8:
            self.publish_chain_diagnostics(now, fresh)
            self.last_diagnostic = now

    def chain_settled(self, stamp):
        return (self.chain_rest_since is not None
                and stamp >= self.chain_rest_since
                and stamp - self.chain_rest_since >= CHAIN_SETTLE_NS)

    def publish_chain_diagnostics(self, now, fresh):
        sample = self.chain
        status = DiagnosticStatus(name=f"finger/{self.name} imu chain", hardware_id=self.name)
        status.level = DiagnosticStatus.OK
        status.message = f"imu chain ({self.control_mode})"
        if sample is None:
            status.level = DiagnosticStatus.STALE
            status.message = "no inertial chain state"
        elif not fresh:
            status.level = DiagnosticStatus.STALE
            status.message = "inertial chain state is stale"
        elif not (isfinite(sample[1]) and isfinite(sample[2])):
            status.level = DiagnosticStatus.STALE
            status.message = "inertial chain state is unavailable"
        elif self.control_mode == "segment" and not self.chain_settled(sample[0]):
            status.level = DiagnosticStatus.WARN
            status.message = "waiting for a low-rate settled interval"
        values = {
            "estimate_source": "imu_chain",
            "control_mode": self.control_mode,
            "estimate_rad": sample[1] if sample and isfinite(sample[1]) else None,
            "rate_rad_s": sample[2] if sample and isfinite(sample[2]) else None,
            "chain_stamp_ns": None if sample is None else sample[0],
            "chain_age_s": None if sample is None else (now - sample[0]) / NS,
            "settled": None if sample is None else self.chain_settled(sample[0]),
            "driving": self.driving,
        }
        status.values = [KeyValue(key=key, value=str(value))
                         for key, value in values.items() if value is not None]
        msg = DiagnosticArray(status=[status])
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(now, NS)
        self.diagnostics.publish(msg)

    def on_flag(self, key, msg):
        self.flags[key] = (time.monotonic(), msg.data)
        if (key == "armed" and not msg.data) or (key == "fault" and msg.data):
            self.clear_target()

    def clear_target(self, reason="motor disarmed, faulted or status timed out"):
        self.pose_deadline = None
        self.streaming = False
        self.pid_settled_since = None
        self.pid.reset()
        self.blocked = None
        if self.target_rad is not None:
            self.target_rad = None
            self.release()
            self.status("held", None, reason)

    def flag_is(self, key, expected):
        row = self.flags.get(key)
        return row is not None and row[1] == expected and time.monotonic() - row[0] <= 2.

    def motion_enabled(self):
        return self.flag_is("armed", True) and self.flag_is("fault", False)

    def release(self):
        if self.driving:
            self.motor.publish(Float64(data=NAN))
            self.driving = False
            self.segment = None
            self.chain_rest_since = None

    def chain_control(self, now_ns):
        """Drive one axis in bounded segments from the synchronized inertial chain sample."""
        sample = self.chain
        if (sample is None
                or not -CHAIN_FUTURE_NS <= now_ns - sample[0] <= CHAIN_STALE_NS):
            self.chain_rest_since = None
            self.release()
            self.note_gate("chain_stale")
            return
        stamp, angle, rate = sample
        estimate = angle if isfinite(angle) else None

        def block(reason, detail=None):
            self.release()
            self.note_gate(reason, detail, estimate=estimate)

        if estimate is None or not isfinite(rate):
            self.chain_rest_since = None
            return block("chain_nan")
        error = self.target_rad - angle
        lo, hi = self.travel
        if self.driving:
            since, start, direction = self.segment
            if (direction > 0 and angle > hi) or (direction < 0 and angle < lo):
                return block("travel_margin")
            braking = max(self.tolerance, max(0., direction * rate) * COAST_S)
            if (now_ns - since >= SEGMENT_NS or abs(wrap(angle - start)) >= SEGMENT_ANGLE
                    or direction * error <= braking):
                return block("segment")
        else:
            if not self.chain_settled(stamp):
                return block("settling")
            if abs(error) <= self.tolerance:
                command_id = self.active_id()
                target = degrees(self.target_rad)
                self.target_rad = self.pose_deadline = self.blocked = None
                self.status("reached", target, command_id=command_id, estimate=angle)
                return
            margin = hi - angle if error > 0 else angle - lo
            if margin <= 0:
                return block("travel_margin")
            direction = copysign(1., error)
            self.segment = (now_ns, angle, direction)
            self.driving = True
        self.note_gate(None, estimate=angle)
        self.motor.publish(Float64(data=self.cal.motor_sign * direction))

    def chain_pid_control(self, now_ns):
        """Drive one axis continuously at 50 Hz using PID over synchronized imu_chain."""
        sample = self.chain
        if (sample is None
                or not -CHAIN_FUTURE_NS <= now_ns - sample[0] <= CHAIN_STALE_NS):
            self.chain_rest_since = None
            self.pid_settled_since = None
            self.pid.reset()
            self.release()
            self.note_gate("chain_stale")
            return
        _, angle, rate = sample
        estimate = angle if isfinite(angle) else None

        def block(reason, detail=None):
            self.pid_settled_since = None
            self.release()
            self.note_gate(reason, detail, estimate=estimate)

        if estimate is None or not isfinite(rate):
            self.chain_rest_since = None
            self.pid.reset()
            return block("chain_nan")

        error = self.target_rad - angle
        lo, hi = self.travel
        if abs(error) <= self.tolerance and abs(rate) <= self.pid.gains.stop_rate_rad_s:
            self.release()
            if self.streaming:
                self.note_gate(None, estimate=angle)
                return
            if self.pid_settled_since is None:
                self.pid_settled_since = now_ns
                self.note_gate(None, estimate=angle)
                return
            if now_ns - self.pid_settled_since < self.pid.gains.settle_ns:
                return
            command_id = self.active_id()
            target = degrees(self.target_rad)
            self.target_rad = self.pose_deadline = self.blocked = None
            self.pid_settled_since = None
            self.pid.reset()
            self.status("reached", target, command_id=command_id, estimate=angle)
            return

        self.pid_settled_since = None
        effort = self.pid.step(error, rate, now_ns, self.tolerance)
        if effort == 0.0:
            self.release()
            self.note_gate(None, estimate=angle)
            return

        if (effort > 0.0 and angle > hi) or (effort < 0.0 and angle < lo):
            self.pid.reset()
            return block("travel_margin")

        self.driving = True
        self.note_gate(None, estimate=angle)
        self.motor.publish(Float64(data=self.cal.motor_sign * effort))

    def control(self):
        """Apply a bounded closed-loop step towards the measured target."""
        if self.target_rad is None:
            return
        if self.pose_deadline is not None and time.monotonic() >= self.pose_deadline:
            self.clear_target("pose target lease expired")
            return
        if self.pose_deadline is None and time.monotonic() >= self.direct_deadline:
            self.clear_target("target timed out")
            return
        if not self.motion_enabled():
            self.clear_target()
            return
        now_ns = time.time_ns()
        if not self.state or now_ns - self.state[-1][1] > .2 * NS:
            self.release()
            self.note_gate("motor_state",
                           estimate=None if self.feedback is None else self.feedback[1])
            return
        if self.control_mode == "pid":
            self.chain_pid_control(now_ns)
        else:
            self.chain_control(now_ns)

    def run(self):
        if self.travel is None:
            message = "read-only; verified travel not configured"
        else:
            message = (
                f"inertial chain ({self.control_mode}); publish /finger/{self.name.lower()}/target_deg "
                "(degrees, FWD positive)"
            )
        self.get_logger().info(message)
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.1)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zero", type=Path, required=True, help="archived zero-reference.json")
    p.add_argument("--joint", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--imu-chain", action="store_true", default=True,
                   help="drive from /finger/imu_chain/state (always enabled)")
    p.add_argument("--verified-travel-deg", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="independently checked free travel; omitted means read-only")
    p.add_argument("--tolerance-deg", type=float, default=degrees(TOLERANCE),
                   help="settled target tolerance (default 2.5)")
    p.add_argument("--control-mode", choices=("segment", "pid"), default="pid",
                   help="IMU chain actuation law: continuous PID (default) or segment stepping")
    p.add_argument("--pid-kp", type=float, default=PidGains.kp, help="PID proportional gain (1/rad)")
    p.add_argument("--pid-ki", type=float, default=PidGains.ki, help="PID integral gain (1/(rad*s))")
    p.add_argument("--pid-kd", type=float, default=PidGains.kd, help="PID derivative damping (s/rad)")
    p.add_argument("--pid-umin", type=float, default=PidGains.u_min, help="Minimum active effort in [0, 1]")
    return p


def main():
    p = parser()
    args = p.parse_args(remove_ros_args(args=sys.argv)[1:])
    travel = args.verified_travel_deg
    tolerance = radians(args.tolerance_deg)
    if not 1. <= args.tolerance_deg <= 15. or not isfinite(tolerance):
        p.error("tolerance-deg must be between 1 and 15")
    if not (0.0 <= args.pid_umin <= 1.0) or not all(
        isfinite(v) and v >= 0.0 for v in (args.pid_kp, args.pid_ki, args.pid_kd, args.pid_umin)
    ):
        p.error("PID gains must be finite non-negative numbers with pid-umin in [0, 1]")
    if travel is not None:
        if os.getenv("RMW_IMPLEMENTATION") != "rmw_fastrtps_cpp":
            p.error("motor control needs Fast DDS for the firmware's STOP service")
        if not (-170 < travel[0] <= 0 <= travel[1] < 170 and travel[0] < travel[1]):
            p.error("verified travel must be a finite increasing interval containing mechanical zero")
    zero = json.loads(args.zero.read_text())
    cal = inertial_calibration(zero, args.joint)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    pid_gains = PidGains(kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd, u_min=args.pid_umin)
    node = JointController(cal, tuple(map(radians, travel)) if travel is not None else None,
                           tolerance, imu_chain=True,
                           control_mode=args.control_mode, pid_gains=pid_gains)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.release()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
