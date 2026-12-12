"""Single-axis error-state EKF for a fixed-upstream bench experiment."""
from math import atan2, isfinite, pi, radians, sqrt

import cv2
import numpy as np

NS = 1_000_000_000


def wrap(q):
    return (q + pi) % (2 * pi) - pi


def vector(values):
    v = np.asarray(values, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("expected a finite 3-vector")
    return v


def unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        raise ValueError("unobservable vector direction")
    return v / norm


class HingeEKF:
    """Integrate gyro motion; only stationary tags can correct angle and bias."""

    # Jetson labels decoded frames on receipt. The bench stream trailed the
    # gyro by ~0.8–0.9 s. Require a *frame stamp* past settling, not just a
    # callback arriving after the wait.
    SETTLE_NS = 1_100_000_000
    MOTION_RATE = radians(1)

    def __init__(self, bias, deadband=radians(5)):
        self.t = self.last_vision = None
        self.angle = self.imu_angle = None
        self.rate = 0.0
        self.bias = self.initial_bias = bias
        self.deadband = deadband
        self.p00, self.p01, self.p11 = 0., 0., radians(2)**2
        self.innovation = self.vision_sigma = None
        self.status = "awaiting_vision"
        self.candidate = None
        self.last_motion = None
        self.last_frame = None

    def settled(self, stamp):
        return self.last_motion is None or stamp - self.last_motion >= self.SETTLE_NS

    def _advance(self, stamp, rate):
        dt = (stamp - self.t) / NS
        if self.angle is not None:
            self.angle = wrap(self.angle + (rate - self.bias) * dt)
            self.imu_angle = wrap(self.imu_angle + (rate - self.initial_bias) * dt)
            self.p00 += dt * (dt * self.p11 - 2 * self.p01 + radians(1.0)**2)
            self.p01 -= dt * self.p11
            self.p11 += dt * radians(.15)**2

    def predict(self, stamp, rate):
        if not isfinite(rate) or self.t is not None and stamp <= self.t:
            return False
        if abs(rate - self.initial_bias) > self.MOTION_RATE:
            self.last_motion = stamp
            self.candidate = None
        if self.t is None or stamp - self.t > 90_000_000:
            if self.t is not None:
                # Motion during a gap is unknown. Do not re-seed from a
                # delayed image of the pose before the gap.
                self.last_motion = stamp
            self.angle = self.imu_angle = self.last_vision = self.candidate = None
            self.status = "awaiting_vision"
        else:
            self._advance(stamp, (self.rate + rate) / 2)
        self.t, self.rate = stamp, rate
        return True

    def correct(self, stamp, angle, sigma, *, driving=False):
        if (self.t is None or not self.t - 600_000_000 < stamp <= self.t + 90_000_000
                or not (isfinite(angle) and isfinite(sigma) and sigma > 0)
                or self.last_frame is not None and stamp <= self.last_frame):
            return False
        self.last_frame = stamp
        self.vision_sigma = sigma
        if driving or not self.settled(stamp):
            self.candidate = None
            # Visibility still matters to the motion interlock. Never rewind
            # the gyro, learn bias, or initialize from a moving image.
            if self.angle is not None:
                self.last_vision = stamp
                self.status = "gyro_tracking"
            self.innovation = None
            return False
        # A stationary observation applies at the current IMU state. Keep the
        # integration cursor on IMU timestamps even for asynchronous frames.
        if self.angle is None:
            self.angle = self.imu_angle = wrap(angle)
            self.p00, self.p01 = sigma**2 + self.deadband**2 / 3, 0.
            self.innovation = 0.
            self.status = "initialized"
        else:
            innovation = self.innovation = wrap(angle - self.angle)
            # No directional evidence inside the unresolved interval.
            residual = innovation - min(self.deadband, max(-self.deadband, innovation))
            if residual == 0:
                # Compatible vision bounds uncertainty without moving the
                # estimate. Use the interval's second moment about our
                # prediction (not about the camera's center).
                variance = sigma**2 + self.deadband**2 / 3 + innovation**2
                if self.p00 > variance:
                    scale = variance / self.p00
                    self.p11 -= (1 - scale) * self.p01**2 / self.p00
                    self.p00 = variance
                    self.p01 *= scale
                self.candidate = None
                self.last_vision = stamp
                self.status = "inside_interval"
                return True
            s = self.p00 + sigma**2
            # Require consistent absolute observations, not innovations:
            # the latter change as each bounded correction is applied.
            previous = self.candidate
            count = (previous[2] + 1 if previous and stamp - previous[0] < .5 * NS
                     and abs(wrap(angle - previous[1])) < radians(4) else 1)
            self.candidate = (stamp, angle, count)
            if count < 3:
                self.status = "awaiting_consensus"
                return False
            # Inflate R instead of clipping state independently of covariance.
            s = max(s, self.p00 * abs(residual) / radians(2))
            k0, k1 = self.p00 / s, self.p01 / s
            self.angle = wrap(self.angle + k0 * residual)
            self.bias += k1 * residual
            self.p11 -= k1 * self.p01
            self.p01 *= 1 - k0
            self.p00 *= 1 - k0
            self.status = "corrected"
        self.last_vision = stamp
        return True

    def fresh(self, stamp):
        return self.angle is not None and 0 <= stamp - self.t <= .12 * NS


def pulse_axis(trials, joint):
    """Positive electrical direction in raw sensor axes, from signed gyro integrals."""
    signed_axes = {1: [], -1: []}
    for trial in trials:
        sign = trial["command_sign"]
        if (trial["joint"] != joint or sign not in signed_axes or not trial["stop_ack"]
                or trial["modeled_delta_rad"] * sign < .05):
            continue
        start, stop = trial["switch_ns"], trial["stop_ns"]
        samples = [row for row in trial["imu"][f"link{joint}"]
                   if start - 650_000_000 < row["stamp_ns"] < stop + 450_000_000]
        pre = [vector(row["gyro_rad_s"]) for row in samples if row["stamp_ns"] < start - 120_000_000]
        motion = sorted((row["stamp_ns"], vector(row["gyro_rad_s"])) for row in samples
                        if row["stamp_ns"] > start - 30_000_000)
        if len(pre) < 5 or len(motion) < 5:
            continue
        stamps = np.array([stamp - start for stamp, _ in motion]) / NS
        if np.any((np.diff(stamps) <= 0) | (np.diff(stamps) > .09)):
            continue
        gyro = np.stack([gyro for _, gyro in motion]) - np.median(pre, axis=0)
        delta = np.diff(stamps) @ ((gyro[1:] + gyro[:-1]) / 2)
        if np.linalg.norm(delta) >= radians(1):
            signed_axes[sign].append(sign * unit(delta))
    if not all(signed_axes.values()):
        raise ValueError(f"need back-and-forth J{joint} gyro pulses with confirmed STOP")
    forward, reverse = [unit(np.mean(signed_axes[sign], axis=0)) for sign in (1, -1)]
    if forward @ reverse < .92:
        raise ValueError(f"J{joint} gyro axis disagrees between motor directions")
    return unit(forward + reverse)


class Calibration:
    """Mechanical zero and signed gyro/AprilTag axes for the selected hinge."""

    def __init__(self, zero, trials, joint=4):
        if joint not in (1, 2, 3, 4):
            raise ValueError("joint must be J1, J2, J3 or J4")
        if joint == 2:
            if zero.get("reference") != "operator_indicated_stationary_j2_zero":
                raise ValueError("J2 needs an operator-indicated stationary j2-zero capture")
        elif zero.get("reference") != "operator_confirmed_mechanical_zero":
            raise ValueError("an operator-confirmed mechanical zero is required")
        self.camera = zero["camera"]
        self.k = np.array(self.camera["p"], dtype=float).reshape(3, 4)[:, :3].copy()
        self.joint = joint
        self.ids = (joint - 1, joint)
        self.imu_links = (joint,) if joint == 1 else self.ids
        # Operator forward poses and archived gravity/pulses establish the
        # polarity: M4 (J1) and M1 (J2) are negative forward, M3/M2 positive.
        self.forward_motor_sign = -1 if joint in (1, 2) else 1
        # IMU axis polarity and motor output polarity are independent. J3's
        # motor wiring is opposite to its calibrated IMU/optical axis.
        self.motor_sign = zero.get("motor_sign", self.forward_motor_sign)
        if self.motor_sign not in (-1, 1):
            raise ValueError(f"J{joint} motor_sign must be -1 or +1")
        imu = zero["imu"]
        links = (joint,) if joint == 1 else (joint - 1, joint)
        if joint == 2:
            bias = {i: vector(imu[f"link{i}"]["gyro_bias_rad_s"]) for i in links}
            gravity = {i: vector(imu[f"link{i}"]["gravity_m_s2"]) for i in links}
        else:
            bias = {i: vector(imu[f"link{i}"]["gyro_bias_sensor_rad_s"]) for i in links}
            gravity = {i: vector(imu[f"link{i}"]["gravity_sensor_m_s2"]) for i in links}
        self.child_bias = bias[joint]
        gc = gravity[joint]
        if joint != 1:
            self.parent_bias = bias[joint - 1]
            self.parent_gravity = unit(gravity[joint - 1])
        self.gravity_norm = float(np.linalg.norm(gc))
        self.axis = self.forward_motor_sign * pulse_axis(trials, joint)
        transverse = self.project(unit(gc))
        if np.linalg.norm(transverse) < .5:
            raise ValueError(f"J{joint} gravity cross-check is unobservable")
        self.gravity_plane = unit(transverse)
        if joint == 2:
            vision = zero["vision"]
            sizes = {i: float(vision["black_side_m"][str(i)]) for i in self.ids}
            self.relative_zero = np.asarray(
                vision["pose_hypotheses_by_reprojection"][0]["T_ID1_from_ID2"],
                dtype=float)[:3, :3]
        else:
            tags = [zero["tags"][str(i)] for i in self.ids]
            sizes = {i: float(tag["black_side_m"]) for i, tag in zip(self.ids, tags)}
            rp, rc = [np.array(tag["T_id0_from_tag"], dtype=float)[:3, :3] for tag in tags]
            self.relative_zero = rp.T @ rc
        # Fixed marker geometry measured on the bench. J1 and J2 turn about
        # -X in the parent tag; J3/J4 share -Z in the zero ID3 frame.
        if joint in (1, 2):
            self.optical_axis = np.array([-1., 0., 0.])
        else:
            forward_axis = np.array([0., 0., -1.])
            self.optical_axis = self.relative_zero @ forward_axis if joint == 3 else forward_axis
        # J2's relative tilt reaches about 32 degrees at its verified forward
        # limit, so its twist gate is wider; the other hinges stay at 26.
        self.tilt_limit = radians(40) if joint == 2 else radians(26)
        # J2's nearly coplanar tags leave two twist branches about 10 degrees
        # apart at some poses; this is the resolution the rig already accepts.
        self.spread_limit = radians(14) if joint == 2 else radians(10)
        quad = np.array([[-1., 1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]])
        self.objects = [quad * sizes[i] / 2 for i in self.ids]

    def project(self, g):
        return g - self.axis * (self.axis @ g)

    def inclination(self, accel):
        norm = np.linalg.norm(accel)
        if not .88 * self.gravity_norm < norm < 1.12 * self.gravity_norm:
            return None
        transverse = self.project(accel / norm)
        if np.linalg.norm(transverse) < .5:
            return None
        # Gravity in the rotating sensor frame turns opposite to the joint.
        return -atan2(self.axis @ np.cross(self.gravity_plane, transverse),
                      self.gravity_plane @ transverse)

    def _poses(self, points, corners):
        q = np.asarray(corners, dtype=float)
        if (q.shape != (4, 2) or not np.isfinite(q).all()
                or not cv2.isContourConvex(q.astype(np.float32))
                or abs(cv2.contourArea(q.astype(np.float32))) < 120):
            return []
        ok, rotations, translations, errors = cv2.solvePnPGeneric(
            points, q, self.k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return []
        return [(cv2.Rodrigues(r)[0], float(e)) for r, t, e in zip(rotations, translations, errors.ravel())
                if isfinite(e) and e <= 1. and t[2, 0] > 0.]

    def optical(self, corners):
        """Twist about the calibrated forward axis in the parent tag frame.

        The planar branches are resolved by reprojection and deviation from
        the measured hinge. A frame that implies different twists for two
        plausible branches is not an absolute anchor.
        """
        if not all(i in corners for i in self.ids):
            return None
        parent, child = [self._poses(obj, corners[i]) for i, obj in zip(self.ids, self.objects)]
        a = self.optical_axis
        candidates = []
        for r3, e3 in parent:
            for r4, e4 in child:
                r = r3.T @ r4 @ self.relative_zero.T
                axial = a @ r @ a
                tilt = float(np.arccos(np.clip(axial, -1., 1.)))
                if tilt <= self.tilt_limit:
                    skew = (r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
                    angle = atan2(a @ skew, np.trace(r) - axial)
                    candidates.append((e3 + e4 + tilt, angle, tilt, max(e3, e4)))
        if not candidates:
            return None
        candidates.sort()
        score, angle, tilt, reprojection = candidates[0]
        spread = max(abs(wrap(a - angle)) for s, a, _, _ in candidates if s <= score + .20)
        if spread > self.spread_limit:
            return None
        size = min(sqrt(abs(cv2.contourArea(np.asarray(corners[i], dtype=np.float32)))) for i in self.ids)
        return angle, radians(1.5) + (1 + reprojection) / size + spread / 2 + tilt / 6
