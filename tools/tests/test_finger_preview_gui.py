"""Unit tests for pure helpers in finger_preview_gui.py (headless-safe)."""
import math
import os
import unittest

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from finger_preview_gui import (
    CAMERA_PRESETS,
    CameraTelemetry,
    PoseTrackingController,
    VideoViewport,
    draw_hand_skeleton,
    imu_bench_to_cad_rad,
    parse_imu_relay_line,
    rotate_frame,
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

    def test_imu_bench_to_cad_rad_with_offsets_and_signs(self):
        vals = [0.1, -0.2, 0.3, 0.4]
        offsets = [0.0, 0.0, 0.0, math.radians(62.0)]
        signs = [-1, 1, -1, -1]
        cad = imu_bench_to_cad_rad(vals, cad_offset_rad=offsets, signs=signs)
        self.assertAlmostEqual(cad[0], -0.1)
        self.assertAlmostEqual(cad[1], -0.2)
        self.assertAlmostEqual(cad[2], -0.3)
        self.assertAlmostEqual(cad[3], math.radians(62.0) - 0.4)

    def test_rotate_frame_dimensions_and_orientation(self):
        img = np.zeros((72, 128, 3), dtype=np.uint8)
        img[0:10, 0:20] = (10, 20, 30)  # top-left marker
        r0 = rotate_frame(cv2, img, 0)
        self.assertEqual(r0.shape, (72, 128, 3))
        r90 = rotate_frame(cv2, img, 90)
        self.assertEqual(r90.shape, (128, 72, 3))
        self.assertTrue(np.array_equal(r90[0, 71], (10, 20, 30)))
        r180 = rotate_frame(cv2, img, 180)
        self.assertEqual(r180.shape, (72, 128, 3))
        r270 = rotate_frame(cv2, img, 270)
        self.assertEqual(r270.shape, (128, 72, 3))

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

    def test_video_viewport_click_emits_normalized_coordinates(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        _ = app
        vp = VideoViewport()
        vp.resize(640, 480)
        vp.show()
        qimg = QtGui.QImage(640, 480, QtGui.QImage.Format.Format_RGB888)
        qimg.fill(QtGui.QColor(30, 30, 30))
        tel = CameraTelemetry(
            fps=30.0, width=640, height=480, hand_count=0,
            selection_state="searching", handedness=None, finger=None, cycles=0,
            target_deg=None, preview_deg=None, raw_angles_deg=None, source_label="mock",
        )
        vp.set_frame(qimg, tel)
        app.processEvents()
        vp.grab()

        emitted: list[tuple[float, float]] = []
        vp.finger_clicked.connect(lambda nx, ny: emitted.append((nx, ny)))
        event = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPointF(320.0, 240.0),
            QtCore.QPointF(320.0, 240.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        vp.mousePressEvent(event)
        self.assertEqual(len(emitted), 1)
        self.assertAlmostEqual(emitted[0][0], 0.5, places=2)
        self.assertAlmostEqual(emitted[0][1], 0.5, places=2)

    def test_pose_tracking_controller_single_and_continuous_modes(self):
        ctrl = PoseTrackingController(stream_hz=10.0)
        self.assertEqual(ctrl.mode, "idle")

        locked_tel = CameraTelemetry(
            fps=30.0, width=640, height=480, hand_count=1,
            selection_state="locked", handedness="Right", finger="index", cycles=0,
            target_deg=(12.5, 1.0, 35.0, 20.0), preview_deg=None,
            raw_angles_deg=(12.5, 1.0, 35.0, 20.0), source_label="mock", palm_ok=True,
        )
        # Idle ignores frames without emitting commands
        self.assertIsNone(ctrl.on_telemetry(locked_tel, 0.0))

        # Single-shot captures once into /finger/pose/target and stops sending further frames
        cmds, msg, vals = ctrl.trigger_single(locked_tel)
        self.assertEqual(ctrl.mode, "single")
        self.assertEqual(vals, (12.5, 1.0, 35.0, 20.0))
        self.assertEqual(cmds, [{"cmd": "target", "deg": [12.5, 1.0, 35.0, 20.0]}])
        self.assertIn("单次捕获", msg)
        self.assertIsNone(ctrl.on_telemetry(locked_tel, 0.2))

        # Continuous mode streams at configured rate and releases cleanly on loss or exit
        self.assertEqual(ctrl.set_mode("continuous"), [])
        self.assertEqual(ctrl.on_telemetry(locked_tel, 1.0),
                         {"cmd": "stream", "deg": [12.5, 1.0, 35.0, 20.0]})
        self.assertIsNone(ctrl.on_telemetry(locked_tel, 1.02))  # throttled
        self.assertEqual(ctrl.on_telemetry(locked_tel, 1.11),
                         {"cmd": "stream", "deg": [12.5, 1.0, 35.0, 20.0]})

        lost_tel = CameraTelemetry(
            fps=30.0, width=640, height=480, hand_count=0,
            selection_state="lost", handedness="Right", finger="index", cycles=0,
            target_deg=None, preview_deg=None, raw_angles_deg=None, source_label="mock",
            palm_ok=False,
        )
        self.assertEqual(ctrl.on_telemetry(lost_tel, 1.15), {"cmd": "release"})
        self.assertIsNone(ctrl.on_telemetry(lost_tel, 1.20))

        # Re-streaming then stopping continuously or via emergency stop sends release / stop
        self.assertEqual(ctrl.on_telemetry(locked_tel, 1.25),
                         {"cmd": "stream", "deg": [12.5, 1.0, 35.0, 20.0]})
        self.assertEqual(ctrl.set_mode("idle"), [{"cmd": "release"}])
        self.assertEqual(ctrl.emergency_stop(), [{"cmd": "stop"}])
        self.assertEqual(ctrl.mode, "idle")


if __name__ == "__main__":
    unittest.main()
