"""Pure, timestamp-driven single-finger selection; no camera or simulator I/O.

A candidate holds one extended finger and four folded fingers for 0.25 s,
then completes six alternating horizontal legs (three round trips). Each leg
must travel 0.6 image palm widths in at least 0.12 s. Progress is discarded on
pose/identity ambiguity, absence, candidate change, or an eight-second timeout.
After locking, finger pose is deliberately irrelevant to identity tracking.
"""

from dataclasses import dataclass
import math

from hand_simulation import FINGER_JOINTS, finger_angles


@dataclass(frozen=True)
class HandObservation:
    handedness: str
    image_landmarks: list[tuple[float, float, float]]
    world_landmarks: list[tuple[float, float, float]]


@dataclass(frozen=True)
class SelectionFrame:
    state: str
    handedness: str | None = None
    finger: str | None = None
    cycles: int = 0
    observation: HandObservation | None = None


@dataclass(frozen=True)
class _Hand:
    observation: HandObservation
    side: str
    wrist: tuple[float, float]
    center: tuple[float, float]
    width: float


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _validated(observation):
    side = observation.handedness.title()
    if side not in ("Left", "Right"):
        return None
    for landmarks in (observation.image_landmarks, observation.world_landmarks):
        if len(landmarks) != 21:
            return None
        for point in landmarks:
            if len(point) != 3 or not all(math.isfinite(value) for value in point):
                return None
    image = observation.image_landmarks
    width = _distance(image[5], image[17])
    if not math.isfinite(width) or width < 1e-5:
        return None
    world = observation.world_landmarks
    forward = tuple(world[9][axis] - world[0][axis] for axis in range(3))
    across = tuple(world[5][axis] - world[17][axis] for axis in range(3))
    length = math.hypot(*forward)
    if not math.isfinite(length) or length < 1e-8:
        return None
    projection = sum(a * b for a, b in zip(across, forward)) / (length * length)
    lateral_length = math.hypot(*(a - projection * b for a, b in zip(across, forward)))
    if not math.isfinite(lateral_length) or lateral_length < 1e-8:
        return None
    center = tuple(sum(image[index][axis] for index in (0, 5, 9, 13, 17)) / 5
                   for axis in range(2))
    if not all(math.isfinite(value) for value in center):
        return None
    return _Hand(observation, side, tuple(image[0][:2]), center, width)


def _point_segment_distance(px: float, py: float,
                            ax: float, ay: float,
                            bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def five_finger_palm_ready(observation: HandObservation,
                           min_palm_span_m: float = 0.015) -> bool:
    """Return True when all 5 fingers & palm arch provide a stable 3D base."""
    hand = _validated(observation)
    if hand is None:
        return False
    world = hand.observation.world_landmarks
    if math.dist(world[5], world[17]) < min_palm_span_m:
        return False
    if math.dist(world[0], world[9]) < min_palm_span_m:
        return False
    for finger, joints in FINGER_JOINTS.items():
        if any(math.dist(world[a], world[b]) < 1e-5
               for a, b in zip(joints, joints[1:])):
            return False
        try:
            angles = finger_angles(world, finger)
        except (ValueError, OverflowError):
            return False
        if not all(math.isfinite(v) for v in (
                angles.mcp, angles.abduction, angles.pip, angles.dip)):
            return False
    return True


def pick_finger_at(observations: list[HandObservation],
                   norm_x: float,
                   norm_y: float,
                   *,
                   hand: str | None = None,
                   max_dist: float = 0.06) -> tuple[str, str] | None:
    """Pick the closest `(handedness, finger)` near `(norm_x, norm_y)` in [0, 1]."""
    if not (math.isfinite(norm_x) and math.isfinite(norm_y)
            and math.isfinite(max_dist) and max_dist > 0):
        return None
    side_filter = None if hand is None else hand.title()
    best_dist = max_dist
    best_match: tuple[str, str] | None = None
    for observation in observations:
        validated = _validated(observation)
        if validated is None:
            continue
        if side_filter is not None and validated.side != side_filter:
            continue
        image = validated.observation.image_landmarks
        for finger, joints in FINGER_JOINTS.items():
            dist = min(
                _point_segment_distance(
                    norm_x, norm_y,
                    image[a][0], image[a][1],
                    image[b][0], image[b][1],
                )
                for a, b in zip(joints, joints[1:])
            )
            if dist <= best_dist:
                best_dist = dist
                best_match = (validated.side, finger)
    return best_match


def _unique_finger(hand):
    """Reject partially open poses as well as multiple fully extended digits.

    A straight thumb pointing sideways is neither a selection gesture nor a
    folded thumb. Thumb selection additionally requires an upright, protruding
    tip, so natural thumb splay and a straight thumb resting across the palm
    cannot masquerade as the requested thumb-up gesture.
    """
    points = hand.observation.world_landmarks
    forward = tuple(points[9][axis] - points[0][axis] for axis in range(3))
    palm_length = math.hypot(*forward)
    forward = tuple(value / palm_length for value in forward)
    palm_width = math.dist(points[5], points[17])
    extended = []
    folded = []
    try:
        for finger, joints in FINGER_JOINTS.items():
            angles = finger_angles(points, finger)
            if not all(math.isfinite(value) for value in
                       (angles.mcp, angles.abduction, angles.pip, angles.dip)):
                return None
            base, _, _, tip = joints
            vector = tuple(points[tip][axis] - points[base][axis] for axis in range(3))
            reach = math.hypot(*vector)
            chain_length = sum(math.dist(points[a], points[b])
                               for a, b in zip(joints, joints[1:]))
            if reach < 1e-8 or chain_length < 1e-8:
                return None
            upright = sum(a * b for a, b in zip(vector, forward)) / reach
            # MediaPipe can report a ~32-degree DIP for a visibly straight
            # index finger. Combine tolerant angles with actual chain reach,
            # rather than requiring every estimated joint to be almost zero.
            straight = (angles.mcp <= 30 and angles.pip <= 30 and angles.dip <= 40
                        and reach / chain_length >= 0.85 and upright >= 0.55)
            tucked = False
            if finger == "thumb":
                beyond_knuckles = sum((points[tip][axis] - points[9][axis]) * forward[axis]
                                      for axis in range(3)) / palm_length
                straight = straight and upright >= 0.65 and beyond_knuckles >= 0.25
                # A straight but tucked thumb is also closed, unlike a splayed one.
                near_palm = math.dist(points[tip], points[9]) <= 0.65 * palm_width
                tucked = near_palm and beyond_knuckles <= 0.1
            # A folded finger can distribute its bend across two joints.
            # Requiring one joint to cross a hard cutoff flickers on real
            # tucked thumbs even while the pose remains visibly closed.
            closed = not straight and (angles.mcp >= 50 or angles.pip >= 45
                                       or angles.dip >= 45
                                       or angles.pip + angles.dip >= 60 or tucked)
            extended.append(straight)
            folded.append(closed)
    except (ValueError, OverflowError):
        return None
    names = tuple(FINGER_JOINTS)
    candidates = [names[index] for index, straight in enumerate(extended)
                  if straight and all(folded[other] for other in range(len(names))
                                      if other != index)]
    return candidates[0] if len(candidates) == 1 else None


class FingerSelector:
    """Select by gesture, then track only the same local hand and fixed digit.

    ``update`` accepts finite, nondecreasing monotonic seconds. Only ``locked``
    frames carry an observation; every other state requires the caller to stop.
    ``cycles`` is completed round trips (completed alternating legs // 2).
    A loss over one second clears the lock, without selecting a visible stranger
    in that same frame. ``reset`` also clears time/history for an explicit R key.
    """

    STABLE_SECONDS = 0.25
    LEG_WIDTHS = 0.6
    LEG_SECONDS = 0.12
    REVERSAL_WIDTHS = 0.15
    MOTION_WIDTHS = 0.04
    GESTURE_SECONDS = 8.0
    LOSS_SECONDS = 1.0

    def __init__(self, hand: str | None = None):
        if hand is not None:
            hand = hand.title()
            if hand not in ("Left", "Right"):
                raise ValueError("Hand filter must be Left, Right, or None")
        self.hand = hand
        self.reset()

    def reset(self) -> None:
        self._state = "searching"
        self._track = None
        self._finger = None
        self._candidate_since = None
        self._seen_at = None
        self._last_now = None
        self._ambiguous = False
        self._legs = 0
        self._tip_x = None
        self._tip_width = None
        self._sample_at = None
        self._position = 0.0
        self._extreme = 0.0
        self._extreme_at = None
        self._motion_since = None
        self._direction = 0

    def _clear(self):
        last_now = self._last_now
        self.reset()
        self._last_now = last_now

    def _frame(self, observation=None):
        return SelectionFrame(self._state,
                              self._track.side if self._track else None,
                              self._finger, self._legs // 2, observation)

    def _matches(self, previous, current, now, reacquiring=False):
        if previous.side != current.side:
            return False
        ratio = current.width / previous.width
        if not 0.67 <= ratio <= 1.5:
            return False
        width = min(previous.width, current.width)
        # No nearest-neighbour fallback: every locally plausible match is an
        # ambiguity. Reacquisition has a tighter, non-expanding spatial gate.
        elapsed = max(0.0, now - self._seen_at)
        gate = (0.65 if reacquiring else 0.45 + 3 * min(elapsed, 0.2)) * width
        return (_distance(previous.wrist, current.wrist) <= gate
                and _distance(previous.center, current.center) <= gate)

    def _start(self, hand, finger, now):
        self._track = hand
        self._finger = finger
        self._seen_at = now
        self._candidate_since = now

    def _begin_wave(self, hand, now):
        self._state = "waving"
        self._tip_x = hand.observation.image_landmarks[FINGER_JOINTS[self._finger][-1]][0]
        self._tip_width = hand.width
        self._sample_at = now
        self._extreme_at = now

    def _wave(self, hand, now):
        tip_x = hand.observation.image_landmarks[FINGER_JOINTS[self._finger][-1]][0]
        elapsed = now - self._sample_at
        if elapsed <= 0:
            return
        displacement = (tip_x - self._tip_x) / ((hand.width + self._tip_width) / 2)
        previous_time = self._sample_at
        self._tip_x, self._tip_width, self._sample_at = tip_x, hand.width, now
        self._position += displacement
        if self._direction == 0:
            distance = self._position - self._extreme
            if abs(distance) < self.MOTION_WIDTHS:
                self._motion_since = None
                return
            if self._motion_since is None:
                self._motion_since = previous_time
            if (abs(displacement) > 1e-9 and abs(distance) >= self.LEG_WIDTHS
                    and now - self._motion_since >= self.LEG_SECONDS):
                self._direction = 1 if distance > 0 else -1
                self._legs = 1
                self._extreme, self._extreme_at = self._position, now
            return
        excursion = (self._position - self._extreme) * self._direction
        if excursion >= -1e-9:
            # Repeated peak frames update time but can never count a leg: a
            # long dwell cannot turn a subsequent instantaneous jump into a
            # sufficiently slow movement.
            self._extreme, self._extreme_at = self._position, now
            return
        if -excursion < self.REVERSAL_WIDTHS:
            return
        if (abs(displacement) > 1e-9 and -excursion >= self.LEG_WIDTHS
                and now - self._extreme_at >= self.LEG_SECONDS):
            self._legs += 1
            self._direction *= -1
            self._extreme, self._extreme_at = self._position, now
            if self._legs == 6:
                self._state = "locked"

    def update(self, observations: list[HandObservation], now_s: float) -> SelectionFrame:
        if not math.isfinite(now_s):
            raise ValueError("Selection time must be finite")
        if self._last_now is not None and now_s < self._last_now:
            raise ValueError("Selection time must be nondecreasing")
        self._last_now = now_s
        hands = []
        for observation in observations:
            hand = _validated(observation)
            if hand is not None and (self.hand is None or hand.side == self.hand):
                hands.append(hand)

        if self._state in ("locked", "lost"):
            if now_s - self._seen_at > self.LOSS_SECONDS:
                self._clear()
                return self._frame()
            matches = [hand for hand in hands
                       if self._matches(self._track, hand, now_s, self._state == "lost")]
            if len(matches) > 1:
                # Once local tracks overlap, a subsequently solitary hand is
                # not proof of which identity survived. Require reselection.
                self._ambiguous = True
            if len(matches) == 1 and not self._ambiguous:
                hand = matches[0]
                try:
                    angles = finger_angles(hand.observation.world_landmarks, self._finger)
                    valid = all(math.isfinite(value) for value in
                                (angles.mcp, angles.abduction, angles.pip, angles.dip))
                except (ValueError, OverflowError):
                    valid = False
                if valid:
                    self._track, self._seen_at, self._state = hand, now_s, "locked"
                    return self._frame(hand.observation)
            self._state = "lost"
            return self._frame()

        candidates = [(hand, finger) for hand in hands
                      if (finger := _unique_finger(hand)) is not None]
        if len(candidates) != 1:
            self._clear()
            return self._frame()
        hand, finger = candidates[0]
        if self._track is not None:
            matches = [item for item in hands if self._matches(self._track, item, now_s)]
            same = len(matches) == 1 and matches[0] is hand and finger == self._finger
            if not same:
                self._clear()
            elif now_s - self._candidate_since > self.GESTURE_SECONDS:
                self._clear()
                return self._frame()
        if self._track is None:
            self._start(hand, finger, now_s)
            return self._frame()
        self._track, self._seen_at = hand, now_s
        if self._state == "searching":
            if now_s - self._candidate_since >= self.STABLE_SECONDS:
                self._begin_wave(hand, now_s)
        else:
            self._wave(hand, now_s)
        return self._frame(hand.observation if self._state == "locked" else None)

    def select(self,
               observations: list[HandObservation],
               handedness: str,
               finger: str,
               now_s: float) -> SelectionFrame:
        """Directly lock a chosen `(handedness, finger)` (e.g. from overlay click)."""
        if not math.isfinite(now_s):
            raise ValueError("Selection time must be finite")
        if self._last_now is not None and now_s < self._last_now:
            raise ValueError("Selection time must be nondecreasing")
        side = handedness.title()
        if side not in ("Left", "Right"):
            raise ValueError(f"Unsupported handedness: {handedness!r}")
        if finger not in FINGER_JOINTS:
            raise ValueError(f"Unsupported finger: {finger!r}")
        if self.hand is not None and side != self.hand:
            raise ValueError(f"Requested hand {side!r} violates hand filter {self.hand!r}")
        self._last_now = now_s
        matches = []
        for observation in observations:
            validated = _validated(observation)
            if validated is not None and validated.side == side:
                matches.append(validated)
        if len(matches) != 1:
            self._clear()
            return self._frame()
        target = matches[0]
        try:
            angles = finger_angles(target.observation.world_landmarks, finger)
            valid = all(math.isfinite(v) for v in (
                angles.mcp, angles.abduction, angles.pip, angles.dip))
        except (ValueError, OverflowError):
            valid = False
        if not valid:
            self._clear()
            return self._frame()
        self._clear()
        self._state = "locked"
        self._track = target
        self._finger = finger
        self._seen_at = now_s
        self._candidate_since = now_s
        return self._frame(target.observation)
