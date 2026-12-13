"""Deterministic selection tests and reusable, camera-free landmark fixtures.

Run: python tools/tests/test_finger_selection.py
Smoke scripts can add tools/tests to sys.path, then import make_observation and
 gesture_frames from test_finger_selection. For example::

    selector = FingerSelector()
    for now, observations in gesture_frames(finger="ring", hand="Left"):
        frame = selector.update(observations, now)
        if frame.state == "locked":
            target = mapper.from_landmarks(frame.observation.world_landmarks, frame.finger)

Every yielded timestamp is explicit; neither fixtures nor tests sleep or use
MediaPipe, a camera, MuJoCo, or hardware. Geometry is real, not mocked.
"""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finger_selection import (
    FingerSelector,
    HandObservation,
    five_finger_palm_ready,
    pick_finger_at,
)
from hand_simulation import FINGER_JOINTS


def make_observation(finger="index", *, hand="Right", shift_widths=0.0,
                     extended=None, bends=None, thumb_pose=None,
                     image_width=0.12, center=(0.5, 0.7)):
    """Build all 21 finite landmarks with genuine articulated finger geometry.

    ``finger`` is the only extended digit by default; None makes a closed hand.
    ``extended`` overrides this with a tuple of extended digit names. ``bends``
    overrides individual (MCP, PIP, DIP) angles in degrees, including after a
    lock. ``thumb_pose`` may be 'splayed' or 'tucked' to build a straight thumb
    that must not be a thumb-selection gesture. ``shift_widths`` translates the
    entire image hand horizontally, without changing hand-local world geometry.
    """
    if extended is None:
        extended = () if finger is None else (finger,)
    bends = {} if bends is None else bends
    points = [(0.0, 0.0, 0.0) for _ in range(21)]
    bases = {"thumb": (1.35, 0.3, 0.0), "index": (0.9, 1.0, 0.0),
             "middle": (0.0, 1.1, 0.0), "ring": (-0.45, 1.0, 0.0),
             "pinky": (-0.9, 0.9, 0.0)}
    for name, joints in FINGER_JOINTS.items():
        points[joints[0]] = bases[name]
        angles = bends.get(name, (0, 0, 0) if name in extended else (65, 75, 35))
        lengths = (0.48, 0.44, 0.37) if name == "thumb" else (0.55, 0.4, 0.3)
        cumulative = 0.0
        for previous, current, length, angle in zip(joints, joints[1:], lengths, angles):
            cumulative += math.radians(angle)
            vector = (0.0, math.cos(cumulative), math.sin(cumulative))
            if name == "thumb" and thumb_pose in ("splayed", "tucked"):
                vector = ((1.0, 0.0, 0.0) if thumb_pose == "splayed"
                          else (-1 / math.hypot(1, 0.2), 0.2 / math.hypot(1, 0.2), 0.0))
            points[current] = tuple(a + length * b for a, b in zip(points[previous], vector))
    if hand == "Left":
        points = [(-x, y, z) for x, y, z in points]
    scale = image_width / math.dist(points[5], points[17])
    image = [(center[0] + shift_widths * image_width + x * scale,
              center[1] - y * scale, z * scale) for x, y, z in points]
    return HandObservation(hand, image, points)


def gesture_frames(*, finger="index", hand="Right", cycles=3, start=0.0,
                   base_shift=0.0, center=(0.5, 0.7), bends=None):
    """Yield (seconds, [observation]) for stable pose plus N full round trips.

    A round trip is two 0.8-palm-width legs, each sampled over 0.24 seconds.
    Every sixth leg locks; this sequence can drive the real SimulationBridge.
    """
    for elapsed in (0.0, 0.13, 0.26):
        yield start + elapsed, [make_observation(finger, hand=hand, bends=bends,
                                               shift_widths=base_shift, center=center)]
    for leg in range(cycles * 2):
        origin, destination = ((0.0, 0.8) if leg % 2 == 0 else (0.8, 0.0))
        for sample in range(1, 4):
            position = origin + (destination - origin) * sample / 3
            now = start + 0.26 + leg * 0.24 + sample * 0.08
            yield now, [make_observation(finger, hand=hand, bends=bends,
                                        shift_widths=base_shift + position, center=center)]


class SelectionTests(unittest.TestCase):
    def drive(self, selector, frames):
        result = None
        for now, observations in frames:
            result = selector.update(observations, now)
        return result

    def locked(self, finger="index", hand="Right"):
        selector = FingerSelector()
        frames = list(gesture_frames(finger=finger, hand=hand))
        frame = self.drive(selector, frames)
        self.assertEqual(frame.state, "locked")
        return selector, frame, frames[-1][0]

    def test_exactly_six_legs_are_required_for_every_finger_and_both_hands(self):
        for finger in FINGER_JOINTS:
            for hand in ("Left", "Right"):
                with self.subTest(finger=finger, hand=hand):
                    selector = FingerSelector()
                    frames = list(gesture_frames(finger=finger, hand=hand))
                    for index, (now, observations) in enumerate(frames):
                        frame = selector.update(observations, now)
                        if index < len(frames) - 1:
                            self.assertNotEqual(frame.state, "locked")
                            self.assertIsNone(frame.observation)
                    self.assertEqual(frame.state, "locked")
                    self.assertEqual(frame.cycles, 3)
                    self.assertEqual((frame.handedness, frame.finger), (hand, finger))
                    self.assertIs(frame.observation, observations[0])

    def test_realistic_straight_pose_dip_estimation_is_tolerated(self):
        # These estimates reproduce joint-angle magnitudes from real
        # MediaPipe pointing-up and thumbs-up observations, not ideal zeroes.
        for finger, angles in (("index", (0.19, 5.92, 31.88)),
                               ("thumb", (2.52, 18.59, 24.12))):
            with self.subTest(finger=finger):
                selector = FingerSelector()
                frame = self.drive(selector, gesture_frames(finger=finger, bends={finger: angles}))
                self.assertEqual((frame.state, frame.finger), ("locked", finger))

    def test_folded_thumb_with_distributed_bend_does_not_reset_progress(self):
        selector = FingerSelector()
        frame = self.drive(selector, gesture_frames(
            bends={"thumb": (27, 31, 44)}))
        self.assertEqual((frame.state, frame.finger, frame.cycles),
                         ("locked", "index", 3))

    def test_two_complete_cycles_are_insufficient_and_progress_is_round_trips(self):
        selector = FingerSelector()
        frames = list(gesture_frames(cycles=2))
        for index, (now, observations) in enumerate(frames):
            frame = selector.update(observations, now)
            if index >= 2 and (index - 2) % 3 == 0:
                self.assertEqual(frame.cycles, ((index - 2) // 3) // 2)
        self.assertEqual((frame.state, frame.cycles), ("waving", 2))

    def test_stable_pose_is_required_before_motion_can_count(self):
        selector = FingerSelector()
        for index in range(6):
            frame = selector.update([make_observation(shift_widths=(index % 2) * 0.1)],
                                    index * 0.04)
            self.assertEqual((frame.state, frame.cycles), ("searching", 0))
        frame = selector.update([make_observation()], 0.26)
        self.assertEqual((frame.state, frame.cycles), ("waving", 0))

    def test_one_way_slide_never_accumulates_return_legs(self):
        selector = FingerSelector()
        self.drive(selector, gesture_frames(cycles=0))
        for step in range(1, 61):
            frame = selector.update([make_observation(shift_widths=step * 0.2)],
                                    0.26 + step * 0.08)
        self.assertEqual((frame.state, frame.cycles), ("waving", 0))

    def test_jitter_and_subthreshold_reversals_never_lock(self):
        for amplitude in (0.015, 0.1, 0.25):
            with self.subTest(amplitude=amplitude):
                selector = FingerSelector()
                self.drive(selector, gesture_frames(cycles=0))
                for step in range(1, 41):
                    frame = selector.update(
                        [make_observation(shift_widths=amplitude * (-1) ** step)],
                        0.26 + step * 0.15)
                self.assertNotEqual(frame.state, "locked")
                self.assertEqual(frame.cycles, 0)

    def test_repeated_frames_do_not_count_and_fast_motion_plus_dwell_is_not_a_leg(self):
        selector = FingerSelector()
        self.drive(selector, gesture_frames(cycles=0))
        observation = make_observation()
        # Move just the image fingertip to isolate the motion-duration gate
        # from the independent palm-identity displacement gate.
        moved = make_observation()
        tip = FINGER_JOINTS["index"][-1]
        x, y, z = moved.image_landmarks[tip]
        moved.image_landmarks[tip] = (x + 0.8 * 0.12, y, z)
        selector.update([observation], 1.0)
        selector.update([moved], 1.01)
        for now in (1.02, 1.2, 1.5, 2.0):
            frame = selector.update([moved], now)
            self.assertEqual((frame.state, frame.cycles), ("waving", 0))
        for _ in range(10):
            frame = selector.update([moved], 2.0)
            self.assertEqual((frame.state, frame.cycles), ("waving", 0))
        # Five genuine later legs would lock if the fast first excursion had
        # secretly counted as leg one (cycles alone cannot expose an odd leg).
        for leg in range(5):
            origin, destination = ((0.8, 0.0) if leg % 2 == 0 else (0.0, 0.8))
            for sample in range(1, 4):
                current = make_observation()
                position = origin + (destination - origin) * sample / 3
                current.image_landmarks[tip] = (x + position * 0.12, y, z)
                frame = selector.update([current], 2.0 + leg * 0.24 + sample * 0.08)
        self.assertEqual((frame.state, frame.cycles), ("waving", 2))

    def test_two_extended_digits_and_half_open_other_finger_are_rejected(self):
        for observation in (make_observation(extended=("index", "middle")),
                            make_observation(extended=("thumb", "index")),
                            make_observation(bends={"ring": (0, 35, 0)})):
            with self.subTest(observation=observation):
                selector = FingerSelector()
                for now in (0.0, 0.3, 0.6, 1.0):
                    frame = selector.update([observation], now)
                self.assertEqual((frame.state, frame.cycles), ("searching", 0))
                self.assertIsNone(frame.finger)

    def test_natural_splayed_or_palm_tucked_straight_thumb_is_not_selected(self):
        for pose in ("splayed", "tucked"):
            with self.subTest(pose=pose):
                selector = FingerSelector()
                for now in (0.0, 0.3, 0.6):
                    frame = selector.update([make_observation("thumb", thumb_pose=pose)], now)
                self.assertEqual(frame.state, "searching")
                self.assertIsNone(frame.finger)
        # A tucked thumb must not prevent selecting one genuinely raised finger.
        selector = FingerSelector()
        frames = [(now, [make_observation(shift_widths=(now - 0.26 if now > 0.26 else 0),
                                          thumb_pose="tucked")]) for now in (0.0, 0.13, 0.26)]
        self.assertEqual(self.drive(selector, frames).state, "waving")

    def test_multiple_candidate_hands_are_ambiguous_even_on_same_side(self):
        for other_side in ("Left", "Right"):
            with self.subTest(other_side=other_side):
                selector = FingerSelector()
                for now, observations in gesture_frames():
                    second = make_observation("ring", hand=other_side, center=(0.8, 0.7))
                    frame = selector.update(observations + [second], now)
                self.assertEqual((frame.state, frame.cycles), ("searching", 0))

    def test_candidate_finger_switch_loses_all_prior_progress(self):
        selector = FingerSelector()
        first = self.drive(selector, gesture_frames(cycles=2))
        self.assertEqual(first.cycles, 2)
        now = 1.23
        frame = selector.update([make_observation("middle")], now)
        self.assertEqual((frame.state, frame.finger, frame.cycles), ("searching", "middle", 0))
        # A fresh two-cycle gesture still cannot inherit the old index progress.
        frame = self.drive(selector, gesture_frames(finger="middle", cycles=2, start=now + 0.01))
        self.assertEqual((frame.state, frame.finger, frame.cycles), ("waving", "middle", 2))

    def test_candidate_hand_switch_does_not_inherit_progress(self):
        selector = FingerSelector()
        self.drive(selector, gesture_frames(cycles=2))
        frame = selector.update([make_observation(hand="Left")], 1.23)
        self.assertEqual((frame.state, frame.handedness, frame.cycles), ("searching", "Left", 0))
        # Same handedness but a distant wrist is a different candidate as well.
        frame = selector.update([make_observation(hand="Left", center=(0.85, 0.7))], 1.24)
        self.assertEqual((frame.state, frame.cycles), ("searching", 0))
        frame = selector.update([make_observation(hand="Left", center=(0.85, 0.7))], 1.4)
        self.assertEqual(frame.state, "searching")

    def test_wrong_pose_missing_candidate_and_ambiguity_clear_progress_immediately(self):
        for replacement in ([], [make_observation(extended=("index", "ring"))],
                            [make_observation(), make_observation("middle", hand="Left")]):
            with self.subTest(replacement=replacement):
                selector = FingerSelector()
                self.drive(selector, gesture_frames(cycles=2))
                frame = selector.update(replacement, 1.23)
                self.assertEqual((frame.state, frame.cycles), ("searching", 0))
                self.assertIsNone(frame.finger)

    def test_left_right_filter_and_array_order_are_independent_of_identity(self):
        for selected in ("Left", "Right"):
            with self.subTest(selected=selected):
                selector = FingerSelector()
                opposite = "Right" if selected == "Left" else "Left"
                for index, (now, observations) in enumerate(gesture_frames(hand=selected)):
                    distractor = make_observation(None, hand=opposite, center=(0.8, 0.7))
                    inputs = observations + [distractor]
                    frame = selector.update(inputs if index % 2 else inputs[::-1], now)
                self.assertEqual((frame.state, frame.handedness), ("locked", selected))
                filtered = FingerSelector(hand=selected.lower())
                for now, observations in gesture_frames(hand=opposite):
                    frame = filtered.update(observations, now)
                self.assertEqual(frame.state, "searching")
                filtered.reset()
                for now, observations in gesture_frames(hand=selected):
                    # An excluded side cannot create selection ambiguity.
                    frame = filtered.update(observations + [make_observation(hand=opposite)], now)
                self.assertEqual((frame.state, frame.handedness), ("locked", selected))

    def test_locked_finger_can_bend_and_other_fingers_cannot_take_over(self):
        for finger in FINGER_JOINTS:
            with self.subTest(finger=finger):
                selector, _, now = self.locked(finger)
                other = "middle" if finger != "middle" else "index"
                bent = make_observation(other, bends={finger: (80, 85, 70)})
                frame = selector.update([bent], now + 0.05)
                self.assertEqual((frame.state, frame.finger, frame.cycles), ("locked", finger, 3))
                self.assertIs(frame.observation, bent)
                all_open = make_observation(extended=tuple(FINGER_JOINTS))
                frame = selector.update([all_open], now + 0.1)
                self.assertEqual((frame.state, frame.finger), ("locked", finger))

    def test_locked_identity_survives_array_reorder_not_same_side_ambiguity(self):
        selector, _, now = self.locked()
        original = make_observation()
        stranger = make_observation("middle", center=(0.8, 0.7))
        for step in range(1, 5):
            inputs = [original, stranger] if step % 2 else [stranger, original]
            frame = selector.update(inputs, now + step * 0.05)
            self.assertEqual((frame.state, frame.finger), ("locked", "index"))
            self.assertIs(frame.observation, original)
        nearby = make_observation("middle", shift_widths=0.1)
        frame = selector.update([original, nearby], now + 0.3)
        self.assertEqual((frame.state, frame.finger), ("lost", "index"))
        self.assertIsNone(frame.observation)
        frame = selector.update([nearby, original], now + 0.35)
        self.assertEqual(frame.state, "lost")
        # Once two local identities overlap, the remaining stranger must not
        # acquire the lock simply because the original disappears next.
        frame = selector.update([nearby], now + 0.4)
        self.assertEqual(frame.state, "lost")
        self.assertIsNone(frame.observation)

    def test_loss_stops_then_local_same_hand_can_reacquire_without_pose_gesture(self):
        selector, _, now = self.locked("ring", "Left")
        frame = selector.update([], now + 0.1)
        self.assertEqual((frame.state, frame.finger), ("lost", "ring"))
        self.assertIsNone(frame.observation)
        bent = make_observation(None, hand="Left", shift_widths=0.15)
        frame = selector.update([bent], now + 0.2)
        self.assertEqual((frame.state, frame.finger), ("locked", "ring"))
        self.assertIs(frame.observation, bent)

    def test_opposite_or_distant_same_side_hand_cannot_reacquire(self):
        for stranger in (make_observation(hand="Left"),
                         make_observation(center=(0.85, 0.7))):
            with self.subTest(stranger=stranger):
                selector, _, now = self.locked()
                frame = selector.update([stranger], now + 0.1)
                self.assertEqual(frame.state, "lost")
                self.assertIsNone(frame.observation)
                frame = selector.update([stranger], now + 0.5)
                self.assertEqual(frame.state, "lost")
                frame = selector.update([stranger], now + 1.01)
                self.assertEqual((frame.state, frame.cycles), ("searching", 0))
                self.assertIsNone(frame.finger)

    def test_lost_timeout_requires_a_fresh_three_cycle_gesture(self):
        selector, _, now = self.locked()
        selector.update([], now + 0.1)
        frame = selector.update([make_observation()], now + 1.01)
        self.assertEqual((frame.state, frame.cycles), ("searching", 0))
        self.assertIsNone(frame.observation)
        frame = self.drive(selector, gesture_frames(cycles=2, start=now + 1.1))
        self.assertEqual((frame.state, frame.cycles), ("waving", 2))

    def test_eight_second_gesture_timeout_clears_progress(self):
        selector = FingerSelector()
        self.drive(selector, gesture_frames(cycles=2))
        frame = selector.update([make_observation()], 8.01)
        self.assertEqual((frame.state, frame.cycles), ("searching", 0))
        self.assertIsNone(frame.finger)
        frame = selector.update([make_observation()], 8.02)
        self.assertEqual((frame.state, frame.cycles), ("searching", 0))

    def test_reset_clears_locked_lost_and_in_progress_state_and_time(self):
        for state in ("waving", "locked", "lost"):
            with self.subTest(state=state):
                selector = FingerSelector(hand="Right")
                last = self.drive(selector, gesture_frames(cycles=2 if state == "waving" else 3))
                if state == "lost":
                    last = selector.update([], 1.8)
                self.assertEqual(last.state, state)
                selector.reset()
                frame = selector.update([], 0.0)
                self.assertEqual((frame.state, frame.cycles), ("searching", 0))
                self.assertIsNone(frame.finger)
                self.assertIsNone(frame.handedness)
                self.assertIsNone(frame.observation)
                # Reset preserves the configured hand filter.
                frame = selector.update([make_observation(hand="Left")], 0.1)
                self.assertEqual(frame.state, "searching")

    def test_nonfinite_image_or_world_geometry_is_rejected_and_breaks_a_lock(self):
        for space in ("image_landmarks", "world_landmarks"):
            for invalid in (math.nan, math.inf, -math.inf):
                with self.subTest(space=space, invalid=invalid):
                    observation = make_observation()
                    getattr(observation, space)[8] = (invalid, 0.0, 0.0)
                    selector = FingerSelector()
                    frame = selector.update([observation], 0.0)
                    self.assertEqual(frame.state, "searching")
                    selector, _, now = self.locked()
                    frame = selector.update([observation], now + 0.1)
                    self.assertEqual(frame.state, "lost")
                    self.assertIsNone(frame.observation)

    def test_degenerate_image_palm_world_palm_and_selected_bones_are_rejected(self):
        for space, target, source in (("image_landmarks", 17, 5),
                                      ("world_landmarks", 17, 5),
                                      ("world_landmarks", 9, 0),
                                      ("world_landmarks", 6, 5)):
            with self.subTest(space=space, target=target, source=source):
                observation = make_observation()
                points = getattr(observation, space)
                points[target] = points[source]
                selector = FingerSelector()
                self.assertEqual(selector.update([observation], 0).state, "searching")
                selector, _, now = self.locked()
                frame = selector.update([observation], now + 0.1)
                self.assertEqual(frame.state, "lost")
                self.assertIsNone(frame.observation)

    def test_missing_landmarks_are_rejected_without_reusing_previous_observation(self):
        for space in ("image_landmarks", "world_landmarks"):
            with self.subTest(space=space):
                observation = make_observation()
                getattr(observation, space).pop()
                selector, _, now = self.locked()
                frame = selector.update([observation], now + 0.1)
                self.assertEqual(frame.state, "lost")
                self.assertIsNone(frame.observation)

    def test_nonfinite_or_decreasing_time_and_invalid_hand_filter_are_errors(self):
        selector = FingerSelector()
        selector.update([], 1.0)
        for now in (0.9, math.nan, math.inf):
            with self.subTest(now=now), self.assertRaises(ValueError):
                selector.update([], now)
        with self.assertRaises(ValueError):
            FingerSelector("unknown")

    def test_five_finger_palm_ready_and_pick_finger_at(self):
        obs = make_observation(extended=("thumb", "index", "middle", "ring", "pinky"))
        self.assertTrue(five_finger_palm_ready(obs))
        # Midpoint on ring middle phalanx in normalized image coordinates
        ring_p = obs.image_landmarks[FINGER_JOINTS["ring"][1]]
        ring_q = obs.image_landmarks[FINGER_JOINTS["ring"][2]]
        mx = (ring_p[0] + ring_q[0]) / 2.0
        my = (ring_p[1] + ring_q[1]) / 2.0
        self.assertEqual(pick_finger_at([obs], mx, my), ("Right", "ring"))
        # Clicking outside hand bounds returns None
        self.assertIsNone(pick_finger_at([obs], 0.01, 0.01))
        # Degenerate palm fails five_finger_palm_ready
        collapsed = make_observation(extended=("index",))
        collapsed.world_landmarks[5] = collapsed.world_landmarks[17]
        self.assertFalse(five_finger_palm_ready(collapsed))

    def test_direct_select_locks_five_finger_open_hand_and_tracks_curl(self):
        selector = FingerSelector()
        open_hand = make_observation(
            hand="Left", extended=("thumb", "index", "middle", "ring", "pinky")
        )
        frame = selector.select([open_hand], "Left", "index", 0.0)
        self.assertEqual(frame.state, "locked")
        self.assertEqual((frame.handedness, frame.finger), ("Left", "index"))
        self.assertIsNotNone(frame.observation)

        curled = make_observation(
            hand="Left",
            extended=("thumb", "middle", "ring", "pinky"),
            bends={"index": (45, 70, 35)},
        )
        tracked = selector.update([curled], 0.1)
        self.assertEqual(tracked.state, "locked")
        self.assertEqual((tracked.handedness, tracked.finger), ("Left", "index"))
        self.assertIsNotNone(tracked.observation)


if __name__ == "__main__":
    unittest.main()
