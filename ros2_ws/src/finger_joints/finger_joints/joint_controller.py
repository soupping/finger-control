"""Estimate and control one calibrated joint independently."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import heapq
import json
from math import copysign, degrees, isfinite, isnan, radians
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

from apriltag_msgs.msg import AprilTagDetectionArray
from builtin_interfaces.msg import Time
import cv2
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Imu, JointState
from std_msgs.msg import Bool, Float64, String

from .single_joint_fusion import Calibration, HingeEKF, NS, wrap

MOTORS = "/finger/motors"
JOINTS = ["J1", "J2", "J3", "J4"]
LAG = 15_000_000  # 15 ms EKF playout lag
TOLERANCE = radians(2.5)
ESTIMATE_PERIOD = .02
COMMAND_PERIOD = .05
PID_COMMAND_PERIOD = .02
POSE_LEASE = .35  # seconds; coordinated setpoints must be renewed by the pose node
MOTION_VISION_AGE = .65 * NS
GYRO_ANCHOR_AGE = 1.25 * NS
OPTICAL_AGE = MOTION_VISION_AGE - LAG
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

GATE_MESSAGES = {
    "motor_state": "motor state is stale or missing",
    "history": "no contiguous gyro samples bracket the capture timestamp",
    "segment": "IMU segment complete; waiting for stationary observations",
    "no_estimate": "no fresh joint estimate",
    "no_tag": "no AprilTag observation",
    "tag_stale": "AprilTag observation is stale",
    "fused_tag_stale": "fused estimate has no recent AprilTag update",
    "disagreement": "estimate disagrees with AprilTag by more than 12 deg",
    "optical_offset": "estimate is within tolerance but AprilTag is not within 5 deg of target",
    "direction": "estimate and AprilTag disagree on the direction of travel",
    "travel_margin": "no verified travel margin remains",
    "settling": "waiting for motion to settle before confirming arrival",
    "gyro_unanchored": "optical-only estimate has no gyro anchor; refusing to drive",
    "chain_stale": "inertial chain state is stale or missing",
    "chain_nan": "inertial chain state is unavailable for this axis",
}


def stamp_ns(msg):
    return msg.header.stamp.sec * NS + msg.header.stamp.nanosec


def inertial_calibration(zero, joint):
    """Motor polarity from a zero reference, without camera or pulse data."""
    if joint not in (1, 2, 3, 4):
        raise ValueError("joint must be J1, J2, J3 or J4")
    default = -1 if joint in (1, 2) else 1
    sign = zero.get("motor_sign", default)
    if sign not in (-1, 1):
        raise ValueError(f"J{joint} motor_sign must be -1 or +1")
    return SimpleNamespace(joint=joint, motor_sign=sign)


class JointController(Node):
    def __init__(self, cal, travel, tolerance=TOLERANCE, imu_chain=False,
                 control_mode="segment", pid_gains=None):
        if control_mode not in ("segment", "pid"):
            raise ValueError(f"control_mode must be 'segment' or 'pid', got {control_mode!r}")
        if control_mode == "pid" and not imu_chain:
            raise ValueError("control_mode='pid' requires imu_chain=True")
        self.joint = cal.joint
        self.tolerance = tolerance
        self.name = f"J{self.joint}"
        super().__init__(f"j{self.joint}_controller")
        self.imu_chain = imu_chain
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
        self.rest_frames = deque(maxlen=3)
        self.capture_stamps = deque(maxlen=24)
        self.angle_history = deque(maxlen=160)
        self.blocked = None  # (command_id, gate) of the active goal's motion block
        self.next_clock_check = 0.
        self.cal = cal
        self.ekf = None if imu_chain else HingeEKF(float(cal.axis @ cal.child_bias))
        self.chain = None
        self.chain_rest_since = None
        self.offset = None
        self.sequence = 0
        self.events = []
        self.infos, self.frames = set(), {}
        self.parent_history = deque(maxlen=100)
        self.state = deque(maxlen=80)
        self.flags = {}
        self.parent = None
        self.quiet_since = None
        self.processed = 0
        self.raw_vision = None
        self.inclination = None
        self.last_diagnostic = 0
        self.parent_level = True
        self.feedback = None
        topic = f"/finger/{self.name.lower()}"
        self.out = self.create_publisher(JointState, topic + "/estimate", 5)
        self.diagnostics = self.create_publisher(DiagnosticArray, topic + "/diagnostics", 5)
        self.result = self.create_publisher(String, topic + "/target_status", 10)
        self.motor = (self.create_publisher(Float64, f"/finger/motor/{self.name}", 1)
                      if self.travel is not None else None)
        self.create_subscription(Float64, topic + "/target_deg", self.on_target, 10)
        self.create_subscription(JointState, "/finger/pose/setpoint", self.on_pose_target, 1)
        if imu_chain:
            self.create_subscription(JointState, CHAIN_TOPIC, self.on_chain_state, 5)
        else:
            for i in self.cal.imu_links:
                self.create_subscription(Imu, f"/finger/imu/link{i}",
                                         lambda msg, i=i: self.on_imu(i, msg), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, "/finger/camera/camera_info", self.on_info,
                                     qos_profile_sensor_data)
            self.create_subscription(Time, "/finger/camera/capture_stamp", self.on_capture_stamp, 5)
            self.create_subscription(AprilTagDetectionArray, "/finger/tags", self.on_tags,
                                     qos_profile_sensor_data)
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
                    target_rad = target
                    if (self.travel is not None and isfinite(target_rad)
                            and self.travel[0] <= target_rad <= self.travel[1]):
                        self.target_rad = target_rad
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

    def clock_offset(self):
        now = time.time_ns()
        recent = [(stamp, recv) for stamp, recv, _ in self.state if now - recv < 2 * NS]
        if len(recent) < 12 or recent[-1][0] - recent[0][0] < .5 * NS:
            return None
        offsets = [recv - stamp for stamp, recv in recent]
        low, high = np.quantile(offsets, [.1, .9])
        if high - low > .15 * NS or abs(low) > 3 * NS:
            return None
        return int(low)

    def current(self, stamp):
        now = time.time_ns()
        return max(self.processed, now - .6 * NS) < stamp <= now + .05 * NS

    def current_vision(self, stamp):
        now = time.time_ns()
        return now - .6 * NS < stamp <= now + .05 * NS

    def queue(self, stamp, kind, payload):
        self.sequence += 1
        heapq.heappush(self.events, (stamp, kind, self.sequence, payload))

    def on_imu(self, i, msg):
        if self.offset is None or msg.header.frame_id != f"link{i}_imu":
            return
        stamp = stamp_ns(msg) + self.offset
        if not self.current(stamp):
            return
        w, a = msg.angular_velocity, msg.linear_acceleration
        gyro, accel = np.array([w.x, w.y, w.z]), np.array([a.x, a.y, a.z])
        if np.isfinite(gyro).all() and np.isfinite(accel).all():
            self.queue(stamp, i, (gyro, accel))

    def on_capture_stamp(self, msg):
        self.capture_stamps.append(msg.sec * NS + msg.nanosec)

    def angle_at(self, stamp):
        """Interpolate only between actual samples from this IMU epoch."""
        after = None
        for t, angle in reversed(self.angle_history):
            if t == stamp:
                return angle
            if t < stamp:
                if after is None or after[0] - t > 90_000_000:
                    return None
                fraction = (stamp - t) / (after[0] - t)
                return wrap(angle + fraction * wrap(after[1] - angle))
            after = (t, angle)
        return None

    def rest_angle(self):
        if len(self.rest_frames) < 3:
            return None
        (first, a), (_, b), (last, c) = self.rest_frames
        if (last - first > MOTION_VISION_AGE or not self.ekf.settled(first)
                or last != self.raw_vision[0]):
            return None
        lo, mid, hi = sorted((0., wrap(b - a), wrap(c - a)))
        return wrap(a + mid) if hi - lo <= radians(4) else None

    def on_info(self, msg):
        camera = self.cal.camera
        key = stamp_ns(msg)
        if not self.current_vision(key):
            return
        if (msg.header.frame_id == camera["frame_id"] and (msg.width, msg.height) ==
                (camera["width"], camera["height"]) and np.allclose(msg.p, camera["p"], rtol=1e-6, atol=.001)):
            self.infos.add(key)
            self.pair(key)

    def on_tags(self, msg):
        if msg.header.frame_id != self.cal.camera["frame_id"]:
            return
        key = stamp_ns(msg)
        if not self.current_vision(key):
            return
        self.frames[key] = {det.id: [(p.x, p.y) for p in reversed(det.corners)]
                            for det in sorted(msg.detections, key=lambda d: d.decision_margin)
                            if det.id in self.cal.ids and det.hamming == 0 and det.decision_margin >= 20}
        self.pair(key)

    def pair(self, stamp):
        if stamp in self.infos and stamp in self.frames:
            self.infos.remove(stamp)
            try:
                obs = self.cal.optical(self.frames.pop(stamp))
            except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
                self.get_logger().warn(f"invalid tag observation: {exc}", throttle_duration_sec=2.)
                return
            if obs is not None and all(map(isfinite, obs)) and obs[1] > 0:
                if stamp > self.processed:
                    self.queue(stamp, 5, obs)
                else:
                    self._observe(stamp, *obs)

    def _observe(self, stamp, angle, sigma):
        if self.raw_vision is not None and stamp <= self.raw_vision[0]:
            return
        self.raw_vision = (stamp, angle, sigma)
        if self.parent_ok_at(stamp):
            self.ekf.correct(stamp, angle, sigma, driving=self.driving)
            if (not self.driving and self.ekf.last_frame == stamp
                    and self.ekf.settled(stamp) and self.ekf.fresh(max(self.processed, stamp))):
                self.rest_frames.append((stamp, angle))

    def tick(self):
        if self.imu_chain:
            self.publish_chain()
            return
        target = time.time_ns() - LAG
        if target < self.processed:
            self.offset = self.raw_vision = self.parent = None
            self.events.clear()
            self.state.clear()
            self.infos.clear()
            self.frames.clear()
            self.reset_gyro()
            self.last_diagnostic = 0
            self.next_clock_check = 0.
        now = time.monotonic()
        if now >= self.next_clock_check:
            self.next_clock_check = now + 1.
            offset = self.clock_offset()
            if offset is not None and (self.offset is None or abs(offset - self.offset) > .025 * NS):
                self.offset = offset
                self.events = [event for event in self.events if event[1] == 5]
                heapq.heapify(self.events)
                self.parent = None
                self.reset_gyro()
        vision_cutoff = time.time_ns() - int(.6 * NS)
        self.infos = {stamp for stamp in self.infos if stamp > vision_cutoff}
        self.frames = {stamp: frame for stamp, frame in self.frames.items() if stamp > vision_cutoff}
        while self.events and self.events[0][0] <= target:
            stamp, kind, _, payload = heapq.heappop(self.events)
            if kind == self.joint - 1:
                gyro, accel = payload
                quiet = self.parent_quiet(accel, gyro)
                self.parent = (stamp, quiet)
                self.parent_history.append((stamp, quiet))
                if not quiet and self.ekf.t is not None:
                    self.reset_gyro()
                self.parent_level = self.parent_at_zero(accel)
            elif kind == self.joint:
                gyro, accel = payload
                if not self.parent_ok(stamp):
                    if self.ekf.t is not None:
                        self.reset_gyro()
                    continue
                rate = float(self.cal.axis @ gyro)
                if not self.ekf.predict(stamp, rate):
                    continue
                if self.ekf.angle is not None:
                    self.angle_history.append((stamp, self.ekf.angle))
                elif self.angle_history:
                    self.angle_history.clear()
                    self.rest_frames.clear()
                if np.linalg.norm(gyro - self.cal.child_bias) >= .09:
                    self.quiet_since = None
                    continue
                if self.quiet_since is None:
                    self.quiet_since = stamp
                if stamp - self.quiet_since >= .14 * NS:
                    # The child inclination includes upstream rotation about
                    # parallel axes. It is only an absolute joint check while
                    # the parent sits at its zero orientation.
                    self.inclination = (self.cal.inclination(accel)
                                        if self.joint == 1 or self.parent_level else None)
                    if (self.joint == 1 and self.inclination is not None
                            and (self.ekf.angle is None
                                 or self.ekf.last_vision is None
                                 or stamp - self.ekf.last_vision > NS)):
                        # The base hinge is fixed to the world, so gravity is
                        # an absolute anchor when the tag pair is unreadable.
                        self.ekf.correct(stamp, self.inclination, radians(3),
                                         driving=False)
            else:
                self._observe(stamp, *payload)
        self.processed = target
        self.feedback = self.estimate(target)
        sample_stamp, angle, velocity, _ = self.feedback
        msg = JointState(name=[self.name], position=[angle], velocity=[velocity])
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(sample_stamp, NS)
        msg.header.frame_id = "base"
        self.out.publish(msg)
        if target - self.last_diagnostic >= NS // 8:
            self.publish_diagnostics(target)
            self.last_diagnostic = target

    def chain_settled(self, stamp):
        return (self.chain_rest_since is not None
                and stamp >= self.chain_rest_since
                and stamp - self.chain_rest_since >= CHAIN_SETTLE_NS)

    def publish_chain(self):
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

    def publish_chain_diagnostics(self, now, fresh):
        sample = self.chain
        status = DiagnosticStatus(name=f"finger/{self.name} imu chain", hardware_id=self.name)
        status.level = DiagnosticStatus.OK
        status.message = "imu chain"
        if sample is None:
            status.level = DiagnosticStatus.STALE
            status.message = "no inertial chain state"
        elif not fresh:
            status.level = DiagnosticStatus.STALE
            status.message = "inertial chain state is stale"
        elif not (isfinite(sample[1]) and isfinite(sample[2])):
            status.level = DiagnosticStatus.STALE
            status.message = "inertial chain state is unavailable"
        elif not self.chain_settled(sample[0]):
            status.level = DiagnosticStatus.WARN
            status.message = "waiting for a low-rate settled interval"
        values = {
            "estimate_source": "imu_chain",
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

    def reset_gyro(self):
        was_tracking = self.ekf.t is not None
        self.ekf = HingeEKF(float(self.cal.axis @ self.cal.child_bias))
        if was_tracking:
            # After parent motion or a clock discontinuity, the next frame
            # may still show the old pose.
            self.ekf.last_motion = time.time_ns()
        self.parent_history.clear()
        self.angle_history.clear()
        self.rest_frames.clear()
        self.capture_stamps.clear()
        self.quiet_since = self.inclination = None

    def estimate(self, stamp):
        ekf = self.ekf
        if self.parent_ok(stamp) and ekf.fresh(stamp) and ekf.angle is not None:
            rate = ekf.rate - ekf.bias
            # Project to the 50 Hz playout time without mutating the filter or
            # integrating past the IMU freshness bound.
            angle = wrap(ekf.angle + rate * (stamp - ekf.t) / NS)
            return stamp, angle, rate, "fused"
        if self.raw_vision is not None and 0 <= stamp - self.raw_vision[0] <= OPTICAL_AGE:
            # Adjacent-tag twist is independent of upstream movement. The
            # archived gyro calibration is not; don't propagate it in this case.
            optical_stamp, angle, _ = self.raw_vision
            return optical_stamp, angle, NAN, "optical"
        return stamp, NAN, NAN, "unavailable"

    def publish_diagnostics(self, stamp):
        ekf = self.ekf
        _, angle, _, source = self.feedback
        vision_age = None if ekf.last_vision is None else (stamp - ekf.last_vision) / NS
        raw = self.raw_vision
        status = DiagnosticStatus(name=f"finger/{self.name} fusion", hardware_id=self.name)
        status.level = DiagnosticStatus.WARN
        if source == "unavailable":
            status.level = DiagnosticStatus.STALE
            status.message = "no valid estimate"
        elif source == "optical":
            status.message = "optical only"
        elif vision_age <= .65:
            status.level = DiagnosticStatus.OK
            status.message = ekf.status
        else:
            status.message = "gyro prediction only"
        aligned = (self.angle_at(raw[0]) if raw and raw[0] in self.capture_stamps else None)
        values = {
            "estimate_source": source,
            "angle_at_capture_rad": aligned,
            "capture_error_rad": wrap(raw[1] - aligned) if aligned is not None else None,
            "rest_frames": len(self.rest_frames),
            "estimate_rad": angle if isfinite(angle) else None,
            "vision_stamp_ns": raw[0] if raw else None,
            "vision_rad": raw[1] if raw else None,
            "vision_sigma_rad": raw[2] if raw else None,
            "vision_age_s": vision_age, "vision_update": ekf.status,
            "imu_only_rad": ekf.imu_angle, "fused_rad": ekf.angle,
            "axis_rate_rad_s": ekf.rate, "bias_rad_s": ekf.bias,
            "innovation_rad": ekf.innovation, "cov_angle_rad2": ekf.p00,
            "cov_angle_bias_rad2_s": ekf.p01, "cov_bias_rad2_s2": ekf.p11,
            "gravity_check_rad": self.inclination if self.quiet_since is not None and source == "fused" else None,
        }
        status.values = [KeyValue(key=key, value=str(value)) for key, value in values.items() if value is not None]
        msg = DiagnosticArray(status=[status])
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, NS)
        self.diagnostics.publish(msg)

    def parent_ok(self, stamp):
        return (self.joint == 1 or self.parent is not None and self.parent[1]
                and 0 <= stamp - self.parent[0] <= .08 * NS)

    def parent_ok_at(self, stamp):
        if self.joint == 1:
            return True
        for p_stamp, quiet in reversed(self.parent_history):
            if p_stamp <= stamp:
                return quiet and 0 <= stamp - p_stamp <= .08 * NS
        return False

    def parent_quiet(self, accel, gyro):
        norm = np.linalg.norm(accel)
        return (np.isfinite(norm) and .85 * 9.81 < norm < 1.15 * 9.81
                and np.linalg.norm(gyro - self.cal.parent_bias) < .12)

    def parent_at_zero(self, accel):
        norm = np.linalg.norm(accel)
        return (np.isfinite(norm) and norm > 0.
                and self.cal.parent_gravity @ (accel / norm) > np.cos(radians(3)))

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
            if self.imu_chain:
                self.chain_rest_since = None
            else:
                self.ekf.last_motion = time.time_ns()
                self.rest_frames.clear()

    def chain_control(self, now_ns):
        """Drive one axis from the synchronized inertial chain sample."""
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
        """Apply a bounded model step towards the measured error; release at arrival."""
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
        if self.imu_chain:
            if self.control_mode == "pid":
                self.chain_pid_control(now_ns)
            else:
                self.chain_control(now_ns)
            return
        if self.feedback is None:
            self.release()
            self.note_gate("no_estimate")
            return
        stamp, angle, rate, source = self.feedback
        vision = self.raw_vision
        estimate = angle if isfinite(angle) else None

        def block(reason, detail=None):
            self.release()
            self.note_gate(reason, detail, estimate=estimate)

        if estimate is None or not 0 <= now_ns - stamp <= .12 * NS:
            return block("no_estimate")
        if source != "fused" or not isfinite(rate):
            return block("gyro_unanchored")
        # AprilTag is an optional absolute anchor for motion.  With a live
        # IMU the fused estimate is enough to drive; a missing or stale tag
        # only produces a warning, never a motion interlock.
        if vision is None or not 0 <= now_ns - vision[0] <= MOTION_VISION_AGE:
            self.get_logger().warn(
                f"{self.name}: no fresh AprilTag; driving on IMU only",
                throttle_duration_sec=2.0)
        error = self.target_rad - angle
        lo, hi = self.travel
        if self.driving:
            since, start, direction = self.segment
            # Only a source-stamped frame can veto motion by comparing
            # angles. A decode/receipt stamp is not a capture time.
            if vision is not None and vision[0] in self.capture_stamps:
                historical = self.angle_at(vision[0])
                if historical is None:
                    return block("history")
                delta = abs(wrap(historical - vision[1]))
                if delta > radians(12):
                    return block("disagreement", f"{degrees(delta):.1f} deg at capture")
            if (direction > 0 and angle > hi) or (direction < 0 and angle < lo):
                return block("travel_margin")
            braking = max(self.tolerance, max(0., direction * rate) * COAST_S)
            if (now_ns - since >= SEGMENT_NS or abs(wrap(angle - start)) >= SEGMENT_ANGLE
                    or direction * error <= braking):
                return block("segment")
        else:
            # Every start, reversal and arrival needs three distinct frames
            # after the last release and gyro settling interval.
            tag = self.rest_angle()
            optical_tag = tag is not None
            if tag is None:
                tag = angle
                self.get_logger().warn(
                    f"{self.name}: no AprilTag at rest; using IMU angle as the arrival check",
                    throttle_duration_sec=2.0)
            if not self.ekf.settled(stamp):
                return block("settling")
            delta = abs(wrap(angle - tag))
            if delta > radians(12):
                return block("disagreement", f"{degrees(delta):.1f} deg at rest")
            tag_error = self.target_rad - tag
            if abs(error) <= self.tolerance:
                if optical_tag and abs(tag_error) > radians(5):
                    return block("optical_offset")
                command_id = self.active_id()
                target = degrees(self.target_rad)
                self.target_rad = self.pose_deadline = self.blocked = None
                self.status("reached", target, command_id=command_id, estimate=angle)
                return
            if error * tag_error < 0 and abs(tag_error) > self.tolerance:
                return block("direction")
            margin = min(hi - angle, hi - tag) if error > 0 else min(angle - lo, tag - lo)
            if margin <= 0:
                return block("travel_margin")
            direction = copysign(1., error)
            self.segment = (now_ns, angle, direction)
            self.rest_frames.clear()
            self.driving = True
        self.note_gate(None, estimate=angle)
        cmd = self.cal.motor_sign * direction
        self.motor.publish(Float64(data=cmd))

    def run(self):
        if self.travel is None:
            message = "read-only; verified travel not configured"
        elif self.imu_chain:
            message = ("inertial chain feedback; publish /finger/%s/target_deg (degrees, FWD positive)"
                       % self.name.lower())
        else:
            message = ("one-shot per-joint feedback; publish /finger/%s/target_deg (degrees, FWD positive)"
                       % self.name.lower())
        self.get_logger().info(message)
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.1)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zero", type=Path, required=True, help="archived zero-reference.json")
    p.add_argument("--joint", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--trial", type=Path, action="append",
                   help="signed pulse record; repeat (not read with --imu-chain)")
    p.add_argument("--imu-chain", action="store_true",
                   help="drive from /finger/imu_chain/state without cameras, tags or link IMUs")
    p.add_argument("--verified-travel-deg", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="independently checked free travel; omitted means read-only")
    p.add_argument("--tolerance-deg", type=float, default=degrees(TOLERANCE),
                   help="settled target tolerance (default 2.5)")
    p.add_argument("--control-mode", choices=("segment", "pid"), default="segment",
                   help="IMU chain actuation law: legacy segment stepping or continuous PID")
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
    if args.control_mode == "pid" and not args.imu_chain:
        p.error("--control-mode pid requires --imu-chain")
    if not (0.0 <= args.pid_umin <= 1.0) or not all(
        isfinite(v) and v >= 0.0 for v in (args.pid_kp, args.pid_ki, args.pid_kd, args.pid_umin)
    ):
        p.error("PID gains must be finite non-negative numbers with pid-umin in [0, 1]")
    if travel is not None:
        if os.getenv("RMW_IMPLEMENTATION") != "rmw_fastrtps_cpp":
            p.error("motor control needs Fast DDS for the firmware's STOP service")
        if not (-170 < travel[0] <= 0 <= travel[1] < 170 and travel[0] < travel[1]):
            p.error("verified travel must be a finite increasing interval containing mechanical zero")
    load = lambda path: json.loads(path.read_text())
    if args.imu_chain:
        cal = inertial_calibration(load(args.zero), args.joint)
    else:
        if not args.trial:
            p.error("--trial is required unless --imu-chain is given")
        cal = Calibration(load(args.zero), [load(path) for path in args.trial], args.joint)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    pid_gains = PidGains(kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd, u_min=args.pid_umin)
    node = JointController(cal, tuple(map(radians, travel)) if travel is not None else None,
                           tolerance, imu_chain=args.imu_chain,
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
