"""Hand geometry, CAD motion and target protocol tests; no camera or serial.

Run in the hand Pixi environment: python tools/tests/test_hand_simulation.py
"""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hand_simulation import (
    DEFAULT_CAD_LINKS_M,
    FINGER_JOINTS,
    FingerAngles,
    FingerMapper,
    RobotLinkageMapper,
    TargetCommands,
    finger_angles,
    palm_base_frame,
)


ROLES = ("flexion", "abduction", "flexion", "flexion")
BOUNDS = ((-35, 35), (-20, 20), (-35, 35), (-35, 35))


def landmarks(mcp=0, pip=0, dip=0, abduction=0, mirrored=False, finger="index"):
    """Build a complete hand, changing only the requested finger's bones.

    Long fingers start along palm-forward; the thumb starts palm-lateral.
    Each chain has independently specified out-of-plane and planar features.
    """
    points = [(0.0, 0.0, 0.0) for _ in range(21)]
    points[1] = (0.75, 0.25, 0.0)
    points[5], points[9] = (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)
    points[13], points[17] = (-0.5, 1.0, 0.0), (-1.0, 1.0, 0.0)
    for name, chain in FINGER_JOINTS.items():
        bends = (mcp, mcp + pip, mcp + pip + dip) if name == finger else (0, 0, 0)
        spread = math.radians(abduction if name == finger else 0)
        for previous, index, angle in zip(chain, chain[1:], bends):
            bend = math.radians(angle)
            longitudinal = math.cos(spread) * math.cos(bend)
            transverse = math.sin(spread) * math.cos(bend)
            vector = ((longitudinal, transverse, math.sin(bend)) if name == "thumb"
                      else (transverse, longitudinal, math.sin(bend)))
            points[index] = tuple(a + b for a, b in zip(points[previous], vector))
    return [(-x if mirrored else x, y, z) for x, y, z in points]


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.mapper = FingerMapper(ROLES, BOUNDS)

    def test_finger_chains_have_standard_order(self):
        self.assertEqual(list(FINGER_JOINTS.items()), [
            ("thumb", (1, 2, 3, 4)),
            ("index", (5, 6, 7, 8)),
            ("middle", (9, 10, 11, 12)),
            ("ring", (13, 14, 15, 16)),
            ("pinky", (17, 18, 19, 20)),
        ])

    def test_straight_finger_is_zero_and_bending_commands_cad_flexion(self):
        straight = self.mapper.from_landmarks(landmarks(), "index")
        for value in straight:
            self.assertAlmostEqual(value, 0.0)
        bent = self.mapper.from_landmarks(landmarks(mcp=45, pip=60, dip=30), "index")
        for actual, expected in zip(bent, (-8.75, 0.0, -35 / 3, -35 / 6)):
            self.assertAlmostEqual(actual, expected)

    def test_each_flexion_target_curls_the_cad_tip_toward_the_palm(self):
        import mujoco
        from simulation.finger_sim.model import load_mujoco_model

        scene = Path(__file__).resolve().parents[2] / "simulation"
        mapper = FingerMapper.from_scene(scene / "scene_config.json")
        model = load_mujoco_model(scene / "models/finger.xml")
        data = mujoco.MjData(model)
        tip = data.site("tip_tcp")
        mujoco.mj_forward(model, data)
        neutral = tip.xpos.copy()
        # CAD -Z is the palm side: the fingertip points that way from J4 at rest.
        palm_side = -data.body("base").xmat.reshape(3, 3)[:, 2]
        self.assertGreater((neutral - data.xanchor[3]) @ palm_side, 0.0)
        for feature in ("mcp", "pip", "dip"):
            with self.subTest(feature=feature):
                bent = landmarks(**{feature: 45})
                data.qpos[:] = [math.radians(q) for q in mapper.from_landmarks(bent, "index")]
                mujoco.mj_forward(model, data)
                self.assertGreater((tip.xpos - neutral) @ palm_side, 0.001)

    def test_independent_pip_and_dip_bends(self):
        pip = finger_angles(landmarks(pip=70), "index")
        dip = finger_angles(landmarks(dip=50), "index")
        self.assertAlmostEqual(pip.mcp, 0)
        self.assertAlmostEqual(pip.pip, 70)
        self.assertAlmostEqual(pip.dip, 0)
        self.assertAlmostEqual(dip.pip, 0)
        self.assertAlmostEqual(dip.dip, 50)

    def test_other_long_fingers_use_their_own_four_bone_points(self):
        for finger in ("middle", "ring", "pinky"):
            with self.subTest(finger=finger):
                points = landmarks(25, 55, 35, -15, finger=finger)
                angles = finger_angles(points, finger)
                for actual, expected in zip(
                        (angles.mcp, angles.abduction, angles.pip, angles.dip),
                        (25, -15, 55, 35)):
                    self.assertAlmostEqual(actual, expected)
                for actual, expected in zip(
                        self.mapper.from_landmarks(points, finger),
                        (-35 * 25 / 180, -5, -35 * 55 / 180, -35 * 35 / 180)):
                    self.assertAlmostEqual(actual, expected)

    def test_thumb_cmc_is_lateral_referenced_and_mcp_ip_are_bone_bends(self):
        neutral = finger_angles(landmarks(), "thumb")
        self.assertEqual(neutral, FingerAngles(0, 0, 0, 0))
        points = landmarks(40, 65, 20, 24, finger="thumb")
        angles = finger_angles(points, "thumb")
        for actual, expected in zip(
                (angles.mcp, angles.abduction, angles.pip, angles.dip),
                (40, 24, 65, 20)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(self.mapper.from_landmarks(points, "thumb"),
                                    (-35 * 40 / 180, 8, -35 * 65 / 180, -35 * 20 / 180)):
            self.assertAlmostEqual(actual, expected)
        planar = finger_angles(landmarks(abduction=-25, finger="thumb"), "thumb")
        self.assertAlmostEqual(planar.mcp, 0)
        self.assertAlmostEqual(planar.abduction, -25)

    def test_changing_another_chain_cannot_move_selected_finger_targets(self):
        baseline = landmarks()
        for changed in FINGER_JOINTS:
            points = landmarks(35, 55, 25, 20, finger=changed)
            for selected in FINGER_JOINTS:
                with self.subTest(changed=changed, selected=selected):
                    actual = self.mapper.from_landmarks(points, selected)
                    if selected == changed:
                        self.assertLess(actual[0], 0)
                        self.assertLess(actual[2], 0)
                        self.assertLess(actual[3], 0)
                    else:
                        self.assertEqual(actual, self.mapper.from_landmarks(baseline, selected))

    def test_mirrored_left_and_right_have_identical_targets_for_each_chain(self):
        for finger in FINGER_JOINTS:
            for spread in (-25, 0, 25):
                with self.subTest(finger=finger, abduction=spread):
                    right = self.mapper.from_landmarks(
                        landmarks(30, 40, 20, spread, finger=finger), finger)
                    left = self.mapper.from_landmarks(
                        landmarks(30, 40, 20, spread, mirrored=True, finger=finger), finger)
                    for a, b in zip(right, left):
                        self.assertAlmostEqual(a, b)
                    self.assertAlmostEqual(right[1], spread / 3)

    def test_abduction_does_not_create_mcp_flexion(self):
        angles = finger_angles(landmarks(abduction=20), "index")
        self.assertAlmostEqual(angles.mcp, 0)
        self.assertAlmostEqual(angles.abduction, 20)

    def test_perpendicular_proximal_bone_has_neutral_planar_signal(self):
        for finger in ("index", "thumb"):
            with self.subTest(finger=finger):
                angles = finger_angles(landmarks(mcp=90, finger=finger), finger)
                self.assertAlmostEqual(angles.mcp, 90)
                self.assertEqual(angles.abduction, 0)

    def test_nonfinite_points_are_rejected_even_outside_selected_chain(self):
        for invalid in (math.nan, math.inf, -math.inf):
            with self.subTest(value=invalid):
                points = landmarks()
                points[6] = (invalid, 1.0, 0.0)
                for finger in ("index", "thumb", "pinky"):
                    with self.assertRaises(ValueError):
                        finger_angles(points, finger)

    def test_missing_malformed_points_and_unknown_finger_are_rejected(self):
        with self.assertRaises(ValueError):
            finger_angles(landmarks()[:-1], "middle")
        malformed = landmarks()
        malformed[3] = (0, 0)
        with self.assertRaises(ValueError):
            finger_angles(malformed, "thumb")
        with self.assertRaises(ValueError):
            self.mapper.from_landmarks(landmarks(), "unknown")

    def test_degenerate_palm_and_each_selected_bone_are_rejected(self):
        for replaced, source in ((9, 0), (17, 5)):
            points = landmarks()
            points[replaced] = points[source]
            with self.subTest(palm_point=replaced), self.assertRaises(ValueError):
                finger_angles(points, "ring")
        collinear = landmarks()
        collinear[5], collinear[17] = (0, 2, 0), (0, 0.5, 0)
        with self.assertRaises(ValueError):
            finger_angles(collinear, "thumb")
        for finger, chain in FINGER_JOINTS.items():
            for source, replaced in zip(chain, chain[1:]):
                points = landmarks()
                points[replaced] = points[source]
                with self.subTest(finger=finger, bone_end=replaced):
                    with self.assertRaises(ValueError):
                        finger_angles(points, finger)

    def test_conservative_envelope_clamps_extreme_inputs(self):
        self.assertEqual(self.mapper.targets(FingerAngles(999, 999, 999, 999)),
                         (-17.5, 10.0, -17.5, -17.5))
        self.assertEqual(self.mapper.targets(FingerAngles(-999, -999, -999, -999)),
                         (0.0, -10.0, 0.0, 0.0))
        asymmetric = FingerMapper(ROLES, ((-2, 10), (-4, 8), (-8, 20), (-9, 30)))
        self.assertEqual(asymmetric.targets(FingerAngles(180, -180, 180, 180)),
                         (-1.0, -2.0, -4.0, -4.5))

    def test_real_long_finger_and_thumb_geometry_saturates_conservative_bounds(self):
        for finger, spread, expected_swing in (("middle", 75, 10), ("thumb", -75, -10)):
            with self.subTest(finger=finger):
                targets = self.mapper.from_landmarks(
                    landmarks(45, 135, 120, spread, finger=finger), finger)
                for actual, expected in zip(targets, (-8.75, expected_swing, -17.5, -17.5)):
                    self.assertAlmostEqual(actual, expected)

    def test_nonfinite_features_and_invalid_scene_bounds_are_rejected(self):
        for invalid in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.mapper.targets(FingerAngles(0, invalid, 0, 0))
        for bounds in (((0, 35),) * 4, ((-35, math.inf),) * 4, ((-35, 35),) * 3):
            with self.assertRaises(ValueError):
                FingerMapper(ROLES, bounds)
        with self.assertRaises(ValueError):
            FingerMapper(("flexion",) * 4, BOUNDS)


class TrackingCommandsTests(unittest.TestCase):
    def setUp(self):
        self.commands = TargetCommands(hz=10)
        self.mapper = FingerMapper(ROLES, BOUNDS)

    def test_loss_stops_immediately_and_reacquisition_sends_fresh_target(self):
        original = self.mapper.from_landmarks(landmarks(mcp=40), "index")
        self.assertTrue(self.commands.update(original, 1.0).startswith("target "))
        # A lost/ambiguous selection has no target, even inside the rate window.
        self.assertEqual(self.commands.update(None, 1.001), "stop")
        self.assertIsNone(self.commands.update(None, 1.002))
        fresh = self.mapper.from_landmarks(landmarks(mcp=60), "index")
        expected = "target " + " ".join(f"{value:.6f}" for value in fresh)
        self.assertEqual(self.commands.update(fresh, 1.003), expected)

    def test_loss_discards_rate_limited_observation_before_reacquisition(self):
        self.commands.update((1, 2, 3, 4), 0)
        self.assertIsNone(self.commands.update((5, 6, 7, 8), 0.01))
        self.assertEqual(self.commands.update(None, 0.02), "stop")
        self.assertIsNone(self.commands.update(None, 0.03))
        self.assertEqual(self.commands.update((9, 10, 11, 12), 0.04),
                         "target 9.000000 10.000000 11.000000 12.000000")

    def test_target_rate_limit_uses_latest_observation_without_replaying(self):
        self.assertEqual(self.commands.update((1, 2, 3, 4), 0),
                         "target 1.000000 2.000000 3.000000 4.000000")
        self.assertIsNone(self.commands.update((5, 6, 7, 8), 0.01))
        self.assertEqual(self.commands.update((9, 10, 11, 12), 0.11),
                         "target 9.000000 10.000000 11.000000 12.000000")

    def test_initially_missing_hand_sends_stop_only_once(self):
        self.assertEqual(self.commands.update(None, 0), "stop")
        self.assertIsNone(self.commands.update(None, 100))

    def test_nonfinite_targets_are_not_serialized(self):
        with self.assertRaises(ValueError):
            self.commands.update((0, math.nan, 0, 0), 0)


def _metric_hand(mcp=35.0, pip=55.0, dip=25.0, abduction=10.0,
                 finger="index", scale_bone=1.0, mirrored=False):
    """Build a realistic metric (~8 cm palm) 21-point hand with configurable bone scale."""
    raw = landmarks(mcp=mcp, pip=pip, dip=dip, abduction=abduction,
                    mirrored=mirrored, finger=finger)
    scaled = [(p[0] * 0.04, p[1] * 0.04, p[2] * 0.04) for p in raw]
    # Re-scale only the chosen finger's segment lengths while keeping exact directions
    if scale_bone != 1.0:
        joints = FINGER_JOINTS[finger]
        cur = list(scaled)
        for prev_i, cur_i in zip(joints, joints[1:]):
            delta = tuple(scaled[cur_i][k] - scaled[prev_i][k] for k in range(3))
            cur[cur_i] = tuple(cur[prev_i][k] + scale_bone * delta[k] for k in range(3))
        scaled = cur
    return scaled


class RobotLinkageMapperTests(unittest.TestCase):
    def test_chirality_consistency_and_bone_length_invariance(self):
        # landmarks() has wrist->MCP along +Y, thumb/index at +X, flexion at +Z:
        # matches make_observation convention (Right when un-mirrored, Left when mirrored).
        for hand, mirrored in (("Right", False), ("Left", True)):
            hand_pts = _metric_hand(mcp=40.0, pip=60.0, dip=25.0, abduction=12.0,
                                    finger="index", scale_bone=1.0, mirrored=mirrored)
            palm = palm_base_frame(hand_pts, hand)
            self.assertEqual(palm.handedness, hand)
            # Flexion side (+Z in _metric_hand) must have same palm_normal sign for Left & Right
            self.assertGreater(palm.palm_normal[2], 0.9)

        base_mapper = RobotLinkageMapper()
        stretched_mapper = RobotLinkageMapper()
        ref = base_mapper.map_landmarks(
            _metric_hand(scale_bone=1.0, mirrored=False), "Right", "index", 0.0
        )
        jitter = stretched_mapper.map_landmarks(
            _metric_hand(scale_bone=1.9, mirrored=False), "Right", "index", 0.0
        )
        for a, b in zip(ref.bench_deg, jitter.bench_deg):
            self.assertAlmostEqual(a, b, places=5)

        # Verify constant CAD FK link lengths regardless of MediaPipe length drift
        for p_a, p_b, expected_len in zip(
            jitter.link_positions_m, jitter.link_positions_m[1:], DEFAULT_CAD_LINKS_M
        ):
            self.assertAlmostEqual(math.dist(p_a, p_b), expected_len, places=6)

    def test_mediapipe_camera_forward_curl_is_positive_bench_angle(self):
        # Simulate real MediaPipe camera world_landmarks (+X right, +Y down, +Z away):
        # un-mirrored physical Right hand palm facing camera (labeled "Left" by MediaPipe),
        # with index curling forward toward the camera (-Z).
        base = _metric_hand(mcp=40.0, pip=55.0, dip=30.0, abduction=0.0, finger="index", mirrored=True)
        # Convert Y-up (+Z curl) -> Y-down (-Z curl toward camera)
        mp_world = [(p[0], -p[1], -p[2]) for p in base]
        res = RobotLinkageMapper().map_landmarks(mp_world, "Left", "index", 0.0)
        self.assertGreater(res.raw_angles.mcp, 30.0)
        self.assertGreater(res.raw_angles.pip, 45.0)
        self.assertGreater(res.raw_angles.dip, 20.0)
        self.assertGreater(res.bench_deg[0], 30.0)
        self.assertGreater(res.bench_deg[2], 45.0)
        self.assertGreater(res.bench_deg[3], 20.0)

    def test_joint_travel_anti_hyperextension_and_total_curl_limits(self):
        mapper = RobotLinkageMapper(max_total_curl_deg=200.0)
        over_curl = _metric_hand(mcp=85.0, pip=85.0, dip=75.0, abduction=45.0, finger="middle")
        res = mapper.map_landmarks(over_curl, "Right", "middle", 0.0)
        j1, j2, j3, j4 = res.bench_deg
        self.assertLessEqual(j2, 30.0 + 1e-6)
        self.assertGreaterEqual(j3, 0.0)
        self.assertGreaterEqual(j4, 0.0)
        self.assertLessEqual(j1 + j3 + j4, 200.0 + 1e-6)
        self.assertTrue(any(res.clamped_axes))

        mapper.reset()
        hyper = _metric_hand(mcp=0.0, pip=-35.0, dip=-25.0, abduction=-25.0, finger="middle")
        res_h = mapper.map_landmarks(hyper, "Right", "middle", 0.0)
        self.assertGreaterEqual(res_h.bench_deg[1], -10.0)
        self.assertGreaterEqual(res_h.bench_deg[2], 0.0)
        self.assertGreaterEqual(res_h.bench_deg[3], 0.0)

    def test_spike_and_rate_limit_dampens_sudden_jump(self):
        mapper = RobotLinkageMapper(max_rate_deg_s=100.0, max_jump_deg=30.0, ema_alpha=0.5)
        initial = mapper.map_landmarks(
            _metric_hand(mcp=0.0, pip=0.0, dip=0.0, abduction=0.0), "Right", "index", 0.0
        )
        stepped = mapper.map_landmarks(
            _metric_hand(mcp=75.0, pip=80.0, dip=60.0, abduction=20.0), "Right", "index", 0.05
        )
        # In 0.05s at max 100 deg/s, per-axis movement must be capped <= 5 deg
        for a, b in zip(initial.bench_deg, stepped.bench_deg):
            self.assertLessEqual(abs(b - a), 5.0 + 1e-6)

    def test_abduction_direction_and_zero_calibration_reset(self):
        mapper = RobotLinkageMapper(ema_alpha=1.0, max_rate_deg_s=1000.0, max_jump_deg=180.0)
        # Positive +lateral sweep in _metric_hand(abduction=+15) should produce negative J2
        # (flipped relative to palm.lateral to match hardware/CAD sweep convention).
        baseline = mapper.map_landmarks(
            _metric_hand(mcp=25.0, pip=40.0, dip=15.0, abduction=0.0), "Right", "index", 0.0
        )
        swept = mapper.map_landmarks(
            _metric_hand(mcp=25.0, pip=40.0, dip=15.0, abduction=15.0), "Right", "index", 0.5
        )
        self.assertLess(swept.raw_angles.abduction, baseline.raw_angles.abduction - 10.0)

        # Calibrating zero at arbitrary posture zeroes both raw_angles and bench_deg immediately
        pose = _metric_hand(mcp=25.0, pip=40.0, dip=15.0, abduction=-20.0)
        mapper.map_landmarks(pose, "Right", "index", 1.0)
        offset = mapper.calibrate_zero()
        self.assertIsNotNone(offset)
        zeroed = mapper.map_landmarks(pose, "Right", "index", 1.1)
        for val in zeroed.bench_deg:
            self.assertAlmostEqual(val, 0.0, places=5)
        for val in (zeroed.raw_angles.mcp, zeroed.raw_angles.abduction,
                    zeroed.raw_angles.pip, zeroed.raw_angles.dip):
            self.assertAlmostEqual(val, 0.0, places=5)

        # Incremental +20 deg PIP flex relative to zeroed pose gives ~+20 deg
        curled = _metric_hand(mcp=25.0, pip=60.0, dip=15.0, abduction=-20.0)
        inc = mapper.map_landmarks(curled, "Right", "index", 1.5)
        self.assertAlmostEqual(inc.bench_deg[2], 20.0, delta=0.1)

        # Clearing zero restores original absolute angle
        mapper.clear_zero()
        restored = mapper.map_landmarks(pose, "Right", "index", 2.0)
        self.assertGreater(restored.bench_deg[1], 10.0)
        self.assertGreater(restored.bench_deg[2], 35.0)


if __name__ == "__main__":
    unittest.main()
