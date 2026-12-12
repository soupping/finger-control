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
