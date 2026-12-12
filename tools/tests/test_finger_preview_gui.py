"""Unit tests for pure helpers in finger_preview_gui.py (headless-safe)."""
import math
import unittest

import cv2
import numpy as np

from finger_preview_gui import (
    CAMERA_PRESETS,
    draw_hand_skeleton,
    imu_bench_to_cad_rad,
    parse_imu_relay_line,
)
from finger_selection import HandObservation, SelectionFrame


class TestFingerPreviewGuiHelpers(unittest.TestCase):
    def test_imu_bench_to_cad_rad_inverts_sign_and_handles_missing(self):
        vals = [0.25, -0.1, float("nan"), None]
        cad = imu_bench_to_cad_rad(vals)
        self.assertAlmostEqual(cad[0], -0.25)
        self.assertAlmostEqual(cad[1], 0.1)
        self.assertIsNone(cad[2])
        self.assertIsNone(cad[3])

    def test_parse_imu_relay_line(self):
        self.assertIsNone(parse_imu_relay_line(""))
        self.assertIsNone(parse_imu_relay_line("Welcome to Ubuntu"))
        self.assertIsNone(parse_imu_relay_line("{not json"))
        self.assertIsNone(parse_imu_relay_line('{"no_type": 1}'))
        parsed = parse_imu_relay_line(
            '{"type": "imu_state", "position_rad": [0.1, 0.2, 0.3, 0.4]}'
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["type"], "imu_state")
        self.assertEqual(parsed["position_rad"], [0.1, 0.2, 0.3, 0.4])

    def test_draw_hand_skeleton_draws_21_landmarks_and_locked_highlight(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Construct a clean 21-point synthetic hand in normalized [0.2, 0.8] image coords
        pts = tuple((0.3 + 0.02 * i, 0.7 - 0.02 * (i % 5), 0.0) for i in range(21))
        obs = HandObservation(handedness="Right", image_landmarks=pts, world_landmarks=pts)
        sel = SelectionFrame(
            state="locked", handedness="Right", finger="index", cycles=3, observation=obs
        )
        draw_hand_skeleton(cv2, frame, [obs], sel, (-10.0, 2.0, -15.0, -12.0), show_skeleton=True)
        # Skeleton + highlight should have painted non-zero pixels
        self.assertGreater(int(np.count_nonzero(frame)), 500)

    def test_camera_presets_complete(self):
        for key in ("oblique", "side", "front", "top"):
            preset = CAMERA_PRESETS[key]
            self.assertEqual(len(preset["lookat"]), 3)
            self.assertGreater(preset["distance"], 0.0)
            self.assertTrue(math.isfinite(preset["azimuth"]))
            self.assertTrue(math.isfinite(preset["elevation"]))


if __name__ == "__main__":
    unittest.main()
