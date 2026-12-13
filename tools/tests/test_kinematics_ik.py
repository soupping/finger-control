"""Unit tests for kinematics_ik.py and phone_imu_bridge.py."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest
import urllib.request

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kinematics_ik import (
    DEFAULT_HOME_Q_DEG,
    DEFAULT_IK_BOUNDS_DEG,
    FingerKinematics,
    phone_spherical_target,
    workspace_trajectory_target,
)
from phone_imu_bridge import PhoneImuServer, PhoneOrientationTracker
from simulation.finger_sim.model import load_mujoco_model


class TestKinematicsAndIK(unittest.TestCase):
    def test_fk_and_jacobian_match_mujoco_exactly(self):
        kin = FingerKinematics()
        model = load_mujoco_model(kin.mjcf_path)
        data = mujoco.MjData(model)

        for q_bench in ((0.0, 0.0, 0.0, 0.0), DEFAULT_HOME_Q_DEG, (42.0, -7.0, 58.0, 35.0)):
            fk = kin.fk(q_bench)
            for idx in range(4):
                data.qpos[idx] = math.radians(kin.cad_zero_deg[idx]) + kin.cad_signs[idx] * math.radians(
                    q_bench[idx]
                )
            mujoco.mj_forward(model, data)
            mj_tip = data.site("tip_tcp").xpos
            self.assertLess(float(np.linalg.norm(np.array(fk.tip_pos_m) - mj_tip)), 1e-6)

            jacp = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jacp, None, model.site("tip_tcp").id)
            mj_jac_bench = jacp * np.array(kin.cad_signs)
            self.assertLess(float(np.linalg.norm(fk.jacobian_pos - mj_jac_bench)), 1e-6)

    def test_ik_converges_for_spherical_phone_and_workspace_trajectories(self):
        kin = FingerKinematics()
        q_cur = DEFAULT_HOME_Q_DEG

        # Upright zero at phone=(0,0,0) must solve exactly to (0, 0, 0, 0)
        ik_zero = kin.solve_ik(phone_spherical_target(kin, 0.0, 0.0, 0.0), q_init_deg=q_cur)
        self.assertTrue(ik_zero.converged)
        self.assertLess(ik_zero.error_m, 1e-4)
        for val in ik_zero.q_deg:
            self.assertAlmostEqual(val, 0.0, places=3)

        for pitch, yaw, roll in ((0.0, 0.0, 0.0), (25.0, 12.0, 5.0), (45.0, 0.0, 10.0), (-12.0, -6.0, 0.0)):
            tgt = phone_spherical_target(kin, pitch, yaw, roll)
            ik = kin.solve_ik(tgt, q_init_deg=q_cur)
            q_cur = ik.q_deg
            self.assertTrue(ik.converged)
            self.assertLess(ik.error_m, 0.002)
            for val, (lo, hi) in zip(ik.q_deg, DEFAULT_IK_BOUNDS_DEG):
                self.assertGreaterEqual(val, lo - 1e-6)
                self.assertLessEqual(val, hi + 1e-6)

        for pat in ("circle", "figure8"):
            for phase in (0.0, 0.8, 1.6, 2.4):
                tgt = workspace_trajectory_target(kin, pat, phase)
                ik = kin.solve_ik(tgt, q_init_deg=q_cur)
                q_cur = ik.q_deg
                self.assertLess(ik.error_m, 0.002)


class TestPhoneImuBridge(unittest.TestCase):
    def test_quaternion_zero_calibration_and_relative_angles(self):
        tracker = PhoneOrientationTracker()
        # First packet auto-seeds reference -> zero output
        s0 = tracker.update_packet({"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0})
        self.assertIsNotNone(s0)
        assert s0 is not None
        self.assertAlmostEqual(s0.pitch_deg, 0.0, places=3)
        self.assertAlmostEqual(s0.roll_deg, 0.0, places=3)
        self.assertAlmostEqual(s0.yaw_deg, 0.0, places=3)

        # Rotate +30 deg around X -> pitch_deg ~ +30 deg
        ang = math.radians(30.0)
        s1 = tracker.update_packet({"qw": math.cos(ang / 2), "qx": math.sin(ang / 2), "qy": 0.0, "qz": 0.0})
        self.assertIsNotNone(s1)
        assert s1 is not None
        self.assertAlmostEqual(s1.pitch_deg, 30.0, places=2)

        # Calibrate current +30 deg posture as new zero
        self.assertTrue(tracker.calibrate_zero())
        s2 = tracker.update_packet({"qw": math.cos(ang / 2), "qx": math.sin(ang / 2), "qy": 0.0, "qz": 0.0})
        self.assertIsNotNone(s2)
        assert s2 is not None
        self.assertAlmostEqual(s2.pitch_deg, 0.0, places=2)

    def test_http_server_serves_page_and_accepts_imu_post(self):
        srv = PhoneImuServer(port=0)
        ok, _ = srv.start()
        self.assertTrue(ok)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn(b"FingerControl", resp.read())

            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.port}/imu",
                data=json.dumps({"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                self.assertEqual(resp.status, 204)
            self.assertIsNotNone(srv.tracker.latest())
        finally:
            srv.stop()

    def test_websocket_http11_handshake_and_masked_frame(self):
        import base64
        import socket
        import time

        srv = PhoneImuServer(port=0)
        ok, _ = srv.start()
        self.assertTrue(ok)
        try:
            with socket.create_connection(("127.0.0.1", srv.port), timeout=3) as s:
                key = base64.b64encode(b"0123456789abcdef").decode("ascii")
                req = (
                    f"GET /ws HTTP/1.1\r\n"
                    f"Host: localhost:{srv.port}\r\n"
                    f"Upgrade: websocket\r\n"
                    f"Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\n"
                    f"Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                s.sendall(req)
                hdr = s.recv(1024).decode("ascii")
                self.assertTrue(hdr.startswith("HTTP/1.1 101 "))
                self.assertIn("Sec-WebSocket-Accept:", hdr)

                # Send a masked RFC6455 text frame after brief pause
                payload = json.dumps(
                    {"qw": 0.96, "qx": 0.28, "qy": 0.0, "qz": 0.0, "src": "ws_test"}
                ).encode("utf-8")
                mask = b"\x12\x34\x56\x78"
                masked = bytes(payload[i] ^ mask[i % 4] for i in range(len(payload)))
                frame = bytes([0x81, 0x80 | len(payload)]) + mask + masked
                s.sendall(frame)
                deadline = time.monotonic() + 1.0
                while srv.tracker.latest() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                latest = srv.tracker.latest()
                self.assertIsNotNone(latest)
                assert latest is not None
                self.assertEqual(latest.source, "ws_test")
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main()
