"""Uncalibrated single-finger proportions for simulation only; no hardware I/O.

World landmarks define an intrinsic palm frame (wrist 0, middle MCP 9,
index MCP 5, little MCP 17). Mirroring the hand preserves these features.
For the four long fingers, MCP flexion is the unsigned out-of-palm-plane
bend and abduction is positive toward the index/thumb side of the palm.
For the thumb (1/2/3/4), the CMC bone is referenced to that lateral axis:
its unsigned out-of-plane bend and in-plane swing toward the fingers drive
J1/J2; MCP/IP bone-to-bone bends drive J3/J4. These are proportional tracking
features, NOT equivalent anatomical degrees of freedom or calibrated angles.

Each 0..90 degree flexion maps from zero to 50% of the negative CAD bound;
+/-30 degree abduction/swing maps to 50% of the corresponding signed bound.
Targets saturate at that conservative envelope, inside the scene bounds.
"""

from dataclasses import dataclass
import json
import math


FINGER_JOINTS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _unit(vector):
    length = math.hypot(*vector)
    if not math.isfinite(length) or length < 1e-8:
        raise ValueError("Degenerate hand landmark geometry")
    return tuple(v / length for v in vector)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _bend(a, b):
    return math.degrees(math.atan2(math.hypot(*_cross(a, b)), _dot(a, b)))


@dataclass(frozen=True)
class FingerAngles:
    mcp: float
    abduction: float
    pip: float
    dip: float


def finger_angles(world_landmarks, finger: str) -> FingerAngles:
    """Return palm-local features for one chosen finger's four-point chain.

    Input remains 21 world-space (x, y, z) triples for the palm reference.
    All points must be finite; the palm frame and chosen bones must be
    nondegenerate. Flexion magnitudes do not distinguish hyperextension.
    For the thumb, the shared mcp/abduction/pip/dip fields represent CMC
    out-of-plane bend, CMC planar swing, MCP bend and IP bend respectively.
    """
    if finger not in FINGER_JOINTS:
        raise ValueError(f"Unknown finger: {finger!r}")
    if len(world_landmarks) != 21:
        raise ValueError("Expected 21 world landmarks")
    points = []
    for point in world_landmarks:
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise ValueError("World landmarks must be finite 3D points")
        points.append(tuple(point))
    forward = _unit(_sub(points[9], points[0]))
    across = _sub(points[5], points[17])
    along = _dot(across, forward)
    lateral = _unit(tuple(a - along * f for a, f in zip(across, forward)))
    normal = _unit(_cross(lateral, forward))
    base, first, second, tip = FINGER_JOINTS[finger]
    proximal = _unit(_sub(points[first], points[base]))
    middle = _unit(_sub(points[second], points[first]))
    distal = _unit(_sub(points[tip], points[second]))
    if finger == "thumb":
        longitudinal = _dot(proximal, lateral)
        transverse = _dot(proximal, forward)
    else:
        longitudinal = _dot(proximal, forward)
        transverse = _dot(proximal, lateral)
    out_of_plane = abs(_dot(proximal, normal))
    # A perpendicular proximal bone has no in-plane direction to measure.
    abduction = (math.degrees(math.atan2(transverse, longitudinal))
                 if math.hypot(transverse, longitudinal) > 1e-8 else 0.0)
    mcp = math.degrees(math.atan2(out_of_plane,
                                 math.hypot(longitudinal, transverse)))
    return FingerAngles(mcp, abduction, _bend(proximal, middle), _bend(middle, distal))


class FingerMapper:
    """Proportionally map finger features into the scene's roles and bounds."""

    def __init__(self, roles, bounds):
        self.roles = tuple(roles)
        if len(self.roles) != 4 or self.roles.count("flexion") != 3 or self.roles.count("abduction") != 1:
            raise ValueError("Scene must define three flexion roles and one abduction role")
        if len(bounds) != 4:
            raise ValueError("Scene must define four exploration ranges")
        self.bounds = tuple(tuple(pair) for pair in bounds)
        for pair in self.bounds:
            if (len(pair) != 2 or not all(math.isfinite(v) for v in pair)
                    or not pair[0] < 0 < pair[1]):
                raise ValueError("Scene ranges must be finite and straddle zero")

    @classmethod
    def from_scene(cls, path):
        config = json.loads(path.read_text(encoding="utf-8"))
        return cls(config["joint_roles"], config["exploration_ranges_deg"])

    def targets(self, angles):
        features = (angles.mcp, angles.abduction, angles.pip, angles.dip)
        if not all(math.isfinite(value) for value in features):
            raise ValueError("Finger angles must be finite")
        flexion = iter((angles.mcp, angles.pip, angles.dip))
        targets = []
        for role, (lower, upper) in zip(self.roles, self.bounds):
            if role == "flexion":
                # The CAD axes J1/J3/J4 rotate away from the palm at positive q.
                fraction = min(0.0, max(-1.0, -next(flexion) / 90.0))
            else:
                fraction = max(-1.0, min(1.0, angles.abduction / 30.0))
            target = fraction * (upper if fraction >= 0 else -lower) * 0.5
            targets.append(max(lower, min(upper, target)))
        return tuple(targets)

    def from_landmarks(self, world_landmarks, finger: str) -> tuple[float, float, float, float]:
        return self.targets(finger_angles(world_landmarks, finger))


class TargetCommands:
    """Latest observation only: rate-limit targets, never delay a loss stop.

    Call only when the simulator is ready to accept commands. Invalid geometry
    is represented by None, exactly like a missing selected hand. Reacquisition
    sends a fresh target immediately, without replaying any previous targets.
    """

    def __init__(self, hz=10.0):
        if not math.isfinite(hz) or hz <= 0:
            raise ValueError("Target update frequency must be positive and finite")
        self.period = 1.0 / hz
        self.last_target_time = -math.inf
        self.tracking = None

    def update(self, target, now):
        if target is None:
            if self.tracking is not False:
                self.tracking = False
                return "stop"
            return None
        if len(target) != 4 or not all(math.isfinite(value) for value in target):
            raise ValueError("Expected four finite simulation targets")
        if self.tracking is not True or now - self.last_target_time >= self.period:
            self.tracking = True
            self.last_target_time = now
            return "target " + " ".join(f"{value:.6f}" for value in target)
        return None


@dataclass(frozen=True)
class PalmBaseFrame:
    """Right/left-handedness-compensated 3D palm coordinate frame from 5 fingers."""

    handedness: str
    origin: tuple[float, float, float]
    forward: tuple[float, float, float]
    lateral: tuple[float, float, float]
    palm_normal: tuple[float, float, float]
    mcp_span_m: float
    palm_length_m: float


def _reject_perp(vec, axis):
    along = _dot(vec, axis)
    return tuple(v - along * a for v, a in zip(vec, axis))


def palm_base_frame(world_landmarks,
                    handedness: str,
                    min_mcp_span_m: float = 0.015) -> PalmBaseFrame:
    """Construct a consistent 3D palm base coordinate frame from wrist + 5 MCP roots.

    Returns orthonormal axes where ``forward`` points wrist->MCP arch, ``lateral``
    points from pinky toward index (radial positive), and ``palm_normal`` always
    points toward the palm / flexion side for both Left and Right hands.
    """
    side = handedness.title()
    if side not in ("Left", "Right"):
        raise ValueError(f"Unsupported handedness: {handedness!r}")
    if len(world_landmarks) != 21:
        raise ValueError("Expected 21 world landmarks")
    points = []
    for point in world_landmarks:
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            raise ValueError("World landmarks must be finite 3D points")
        points.append(tuple(float(v) for v in point))

    mcp_indices = (5, 9, 13, 17)
    mcp_mid = tuple(sum(points[i][axis] for i in mcp_indices) / 4.0 for axis in range(3))
    palm_vec = _sub(mcp_mid, points[0])
    palm_length = math.hypot(*palm_vec)
    across_vec = _sub(points[5], points[17])
    mcp_span = math.hypot(*across_vec)
    thumb_pinky_span = math.dist(points[1], points[17])
    if (palm_length < min_mcp_span_m
            or mcp_span < min_mcp_span_m
            or thumb_pinky_span < min_mcp_span_m):
        raise ValueError("Five-finger palm arch too small or degenerate")

    forward = _unit(palm_vec)
    lateral_proj = _reject_perp(across_vec, forward)
    if math.hypot(*lateral_proj) < min_mcp_span_m * 0.5:
        raise ValueError("Degenerate lateral palm span")
    lateral = _unit(lateral_proj)
    chirality = 1.0 if side == "Right" else -1.0
    palm_normal = _unit(tuple(chirality * c for c in _cross(lateral, forward)))
    return PalmBaseFrame(
        handedness=side,
        origin=points[0],
        forward=forward,
        lateral=lateral,
        palm_normal=palm_normal,
        mcp_span_m=mcp_span,
        palm_length_m=palm_length,
    )


def _signed_linkage_angles(world_landmarks,
                           handedness: str,
                           finger: str,
                           palm: PalmBaseFrame) -> FingerAngles:
    """Compute length-invariant signed joint angles in the palm sagittal frame."""
    if finger not in FINGER_JOINTS:
        raise ValueError(f"Unknown finger: {finger!r}")
    j0, j1, j2, j3 = FINGER_JOINTS[finger]
    u1 = _unit(_sub(world_landmarks[j1], world_landmarks[j0]))
    u2 = _unit(_sub(world_landmarks[j2], world_landmarks[j1]))
    u3 = _unit(_sub(world_landmarks[j3], world_landmarks[j2]))

    if finger == "thumb":
        angles = finger_angles(world_landmarks, "thumb")
        # Keep signed directional MCP/IP flexion by reusing base-to-palm orientation.
        n1 = _dot(u1, palm.palm_normal)
        return FingerAngles(
            angles.mcp if n1 >= 0 else -angles.mcp,
            -angles.abduction,
            angles.pip,
            angles.dip,
        )

    f1 = _dot(u1, palm.forward)
    l1 = _dot(u1, palm.lateral)
    n1 = _dot(u1, palm.palm_normal)
    mcp_deg = math.degrees(math.atan2(n1, f1))
    abd_deg = math.degrees(math.atan2(-l1, max(1e-6, math.hypot(f1, n1))))

    chirality = 1.0 if palm.handedness == "Right" else -1.0
    lat1_vec = _reject_perp(palm.lateral, u1)
    u_lat1 = _unit(lat1_vec) if math.hypot(*lat1_vec) > 1e-4 else palm.lateral
    e_bend1 = _unit(tuple(chirality * c for c in _cross(u_lat1, u1)))
    pip_deg = math.degrees(math.atan2(_dot(u2, e_bend1), _dot(u2, u1)))

    lat2_vec = _reject_perp(u_lat1, u2)
    u_lat2 = _unit(lat2_vec) if math.hypot(*lat2_vec) > 1e-4 else u_lat1
    e_bend2 = _unit(tuple(chirality * c for c in _cross(u_lat2, u2)))
    dip_deg = math.degrees(math.atan2(_dot(u3, e_bend2), _dot(u3, u2)))
    return FingerAngles(mcp_deg, abd_deg, pip_deg, dip_deg)


@dataclass(frozen=True)
class ConstrainedRobotMapping:
    """Constrained 4-DOF bench_fwd targets (deg) plus constant-length CAD FK."""

    bench_deg: tuple[float, float, float, float]
    raw_angles: FingerAngles
    clamped_axes: tuple[bool, bool, bool, bool]
    link_positions_m: tuple[tuple[float, float, float], ...]


DEFAULT_BENCH_TRAVEL_DEG: tuple[tuple[float, float], ...] = (
    (-90.0, 90.0),   # J1 MCP flexion (FWD+)
    (-10.0, 30.0),   # J2 roll/abduction
    (0.0, 90.0),     # J3 PIP flexion
    (-90.0, 90.0),   # J4 DIP flexion
)

DEFAULT_FLEXION_LIMITS_DEG: tuple[tuple[float, float], ...] = (
    (-15.0, 85.0),   # J1: slight extension + full curl
    (-10.0, 30.0),   # J2: hardware roll limit
    (0.0, 90.0),     # J3: prevent PIP backward hyperextension
    (0.0, 80.0),     # J4: prevent DIP backward hyperextension
)

# Measured segment lengths (m) from simulation/models/finger.xml kinematics.
DEFAULT_CAD_LINKS_M: tuple[float, float, float, float] = (
    0.0236,  # J1 -> J2
    0.0412,  # J2 -> J3
    0.0388,  # J3 -> J4
    0.0471,  # J4 -> fingertip
)


def _forward_kinematics_4dof(
    bench_deg: tuple[float, float, float, float],
    links_m: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], ...]:
    """Constant-length 4-DOF FK in finger-local coords: +X forward, +Y lateral, +Z flex."""
    j1, j2, j3, j4 = (math.radians(v) for v in bench_deg)
    l1, l2, l3, l4 = links_m
    p0 = (0.0, 0.0, 0.0)
    c1, s1 = math.cos(j1), math.sin(j1)
    lat_y = math.sin(j2)
    c_abd = math.cos(j2)
    d_prox = _unit((c1 * c_abd, lat_y, s1 * c_abd))
    a13 = j1 + j3
    d_mid = _unit((math.cos(a13) * c_abd, lat_y, math.sin(a13) * c_abd))
    a134 = j1 + j3 + j4
    d_tip = _unit((math.cos(a134) * c_abd, lat_y, math.sin(a134) * c_abd))

    p1 = (l1 * c1, 0.0, l1 * s1)
    p2 = tuple(p1[i] + l2 * d_prox[i] for i in range(3))
    p3 = tuple(p2[i] + l3 * d_mid[i] for i in range(3))
    p4 = tuple(p3[i] + l4 * d_tip[i] for i in range(3))
    return (p0, p1, p2, p3, p4)


class RobotLinkageMapper:
    """Map normalized 5-finger MediaPipe landmarks onto constrained 4-joint CAD kinematics.

    1. Builds a 5-finger palm base coordinate frame (immune to hand side).
    2. Extracts direction-only bone angles (immune to MediaPipe bone length drift).
    3. Enforces per-joint travel + anti-hyperextension bounds and total linkage curl cap.
    4. Applies spike rejection, EMA smoothing, and angular velocity limits.
    5. Evaluates constant-length CAD forward kinematics for 4 rigid links.
    """

    def __init__(
        self,
        travel_deg: tuple[tuple[float, float], ...] = DEFAULT_BENCH_TRAVEL_DEG,
        flexion_limits_deg: tuple[tuple[float, float], ...] = DEFAULT_FLEXION_LIMITS_DEG,
        link_lengths_m: tuple[float, float, float, float] = DEFAULT_CAD_LINKS_M,
        max_total_curl_deg: float = 220.0,
        max_rate_deg_s: float = 160.0,
        max_jump_deg: float = 45.0,
        ema_alpha: float = 0.45,
        min_mcp_span_m: float = 0.015,
    ):
        if len(travel_deg) != 4 or len(flexion_limits_deg) != 4 or len(link_lengths_m) != 4:
            raise ValueError("Expected four joint limits and four link lengths")
        self.bounds_deg = tuple(
            (max(t[0], f[0]), min(t[1], f[1]))
            for t, f in zip(travel_deg, flexion_limits_deg)
        )
        for lo, hi in self.bounds_deg:
            if lo > hi:
                raise ValueError(f"Empty joint bound interval ({lo}, {hi})")
        self.link_lengths_m = tuple(float(v) for v in link_lengths_m)
        self.max_total_curl_deg = float(max_total_curl_deg)
        self.max_rate_deg_s = float(max_rate_deg_s)
        self.max_jump_deg = float(max_jump_deg)
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.min_mcp_span_m = float(min_mcp_span_m)
        self.zero_offset_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._last_raw_deg: tuple[float, float, float, float] | None = None
        self._prev_deg: tuple[float, float, float, float] | None = None
        self._prev_time: float | None = None

    def reset(self, *, clear_zero: bool = False) -> None:
        self._prev_deg = None
        self._prev_time = None
        self._last_raw_deg = None
        if clear_zero:
            self.zero_offset_deg = (0.0, 0.0, 0.0, 0.0)

    def set_zero_offset(self, offset_deg: tuple[float, float, float, float]) -> None:
        if len(offset_deg) != 4 or not all(math.isfinite(v) for v in offset_deg):
            raise ValueError("Expected four finite zero-offset degrees")
        self.zero_offset_deg = tuple(float(v) for v in offset_deg)
        self._prev_deg = (0.0, 0.0, 0.0, 0.0)

    def calibrate_zero(self) -> tuple[float, float, float, float] | None:
        """Capture the latest unzeroed posture as the new zero reference."""
        if self._last_raw_deg is None:
            return None
        self.set_zero_offset(self._last_raw_deg)
        return self.zero_offset_deg

    def clear_zero(self) -> None:
        self.zero_offset_deg = (0.0, 0.0, 0.0, 0.0)
        self._prev_deg = None

    def map_landmarks(
        self,
        world_landmarks,
        handedness: str,
        finger: str,
        now_s: float | None = None,
    ) -> ConstrainedRobotMapping:
        palm = palm_base_frame(world_landmarks, handedness, self.min_mcp_span_m)
        raw = _signed_linkage_angles(world_landmarks, handedness, finger, palm)
        unzeroed = (raw.mcp, raw.abduction, raw.pip, raw.dip)
        self._last_raw_deg = unzeroed
        rel = [u - z for u, z in zip(unzeroed, self.zero_offset_deg)]
        rel_angles = FingerAngles(rel[0], rel[1], rel[2], rel[3])
        candidate = list(rel)
        clamped = [False, False, False, False]

        # 1. Per-joint mechanical travel & anti-hyperextension limits
        for idx, (lo, hi) in enumerate(self.bounds_deg):
            if candidate[idx] < lo:
                candidate[idx] = lo
                clamped[idx] = True
            elif candidate[idx] > hi:
                candidate[idx] = hi
                clamped[idx] = True

        # 2. Total 4-link flexion envelope constraint (prevents linkage self-collision)
        pos_flex = [max(0.0, candidate[0]), max(0.0, candidate[2]), max(0.0, candidate[3])]
        curl_sum = sum(pos_flex)
        if curl_sum > self.max_total_curl_deg and curl_sum > 1e-6:
            scale = self.max_total_curl_deg / curl_sum
            for pos_i, joint_i in enumerate((0, 2, 3)):
                if pos_flex[pos_i] > 0.0:
                    candidate[joint_i] = pos_flex[pos_i] * scale
                    clamped[joint_i] = True

        # 3. Spike clamp + EMA + slew-rate limit
        if self._prev_deg is not None:
            dt = 0.0
            if now_s is not None and self._prev_time is not None:
                dt = max(0.0, now_s - self._prev_time)
            smoothed = []
            for idx, (prev_v, cur_v) in enumerate(zip(self._prev_deg, candidate)):
                delta = cur_v - prev_v
                if abs(delta) > self.max_jump_deg:
                    cur_v = prev_v + math.copysign(self.max_jump_deg, delta)
                    clamped[idx] = True
                filt_v = self.ema_alpha * cur_v + (1.0 - self.ema_alpha) * prev_v
                if dt > 1e-6:
                    max_step = self.max_rate_deg_s * dt
                    step = filt_v - prev_v
                    if abs(step) > max_step:
                        filt_v = prev_v + math.copysign(max_step, step)
                lo, hi = self.bounds_deg[idx]
                filt_v = max(lo, min(hi, filt_v))
                smoothed.append(filt_v)
            candidate = smoothed

        bench_deg = (
            float(candidate[0]),
            float(candidate[1]),
            float(candidate[2]),
            float(candidate[3]),
        )
        self._prev_deg = bench_deg
        if now_s is not None:
            self._prev_time = float(now_s)
        fk_positions = _forward_kinematics_4dof(bench_deg, self.link_lengths_m)
        return ConstrainedRobotMapping(
            bench_deg=bench_deg,
            raw_angles=rel_angles,
            clamped_axes=(clamped[0], clamped[1], clamped[2], clamped[3]),
            link_positions_m=fk_positions,
        )
