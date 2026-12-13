import unittest
from pathlib import Path

import numpy as np

from finger_joints.inertial import ChainEKF, ClockAligner, Geometry, Synchronizer, MIN_LEVER, NS


class TestChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[4]
        cls.model = Geometry.load(root / 'ros2_ws/calibration/2026-11-30',
                                  root / 'simulation/models/manifest.json',
                                  root / 'simulation/imu_mount_cad_20261123.json')

    def setUp(self):
        self.f = ChainEKF(self.model)
        self.stamp = 0

    def samples(self, angles, rates=(0, 0, 0, 0), count=1):
        # Independent forward kinematics: propagate the parent angular velocity
        # in each child's frame before adding its relative hinge speed.
        up, w = self.model.up, np.zeros(3)
        batch = np.column_stack((self.model.zero_gyro, self.model.zero_accel))
        for i, (a, q, dq) in enumerate(zip(self.model.axes, np.radians(angles), np.radians(rates))):
            def back(v):
                return v * np.cos(q) - np.cross(a, v) * np.sin(q) + a * (a @ v) * (1 - np.cos(q))
            up = back(up)
            w = back(w) + a * dq
            inv = self.model.mounts[i].T
            batch[i, :3] += inv @ w
            batch[i, 3:] += inv @ (up - self.model.up) * self.f.norm[i]
        for _ in range(count):
            self.stamp += 10_000_000
            self.f.step(self.stamp, batch)

    def test_parent_only_and_relative_flexion(self):
        self.samples([0]*4, count=60)
        for i in range(1, 101):
            self.samples([.3*i, 0, 0, 0], [30, 0, 0, 0])
        self.samples([30, 0, 0, 0])
        np.testing.assert_allclose(np.degrees(self.f.angle), [30, 0, 0, 0], atol=.01)
        for i in range(1, 101):
            self.samples([30, .1*i, .2*i, -.15*i], [0, 10, 20, -15])
        self.samples([30, 10, 20, -15])
        np.testing.assert_allclose(np.degrees(self.f.angle), [30, 10, 20, -15], atol=.01)

    def test_bent_start_is_not_mechanical_zero(self):
        self.samples([22, 0, 30, 0], count=100)
        self.assertTrue(self.f.valid)
        np.testing.assert_allclose(np.degrees(self.f.angle), [22, 0, 30, 0], atol=2)

    def test_horizontal_start_does_not_invent_j2(self):
        self.samples([90, 10, 0, 0], count=60)
        self.assertTrue(self.f.valid)
        self.assertLess(self.f.lever[1], MIN_LEVER)
        self.assertAlmostEqual(np.degrees(self.f.angle[0]), 90., delta=1.)
        self.assertAlmostEqual(np.degrees(self.f.angle[1]), 0., delta=1e-6)
        self.stamp += 300_000_000
        self.samples([0]*4, count=100)
        self.assertTrue(self.f.valid)
        np.testing.assert_allclose(np.degrees(self.f.angle), [0, 0, 0, 0], atol=.5)

    def test_bent_j1_startup_seeds_all_joints_when_j2_weak(self):
        self.samples([67, 0, 0, 0], count=60)
        self.assertTrue(self.f.valid)
        self.assertLess(self.f.lever[1], MIN_LEVER)
        np.testing.assert_allclose(np.degrees(self.f.angle), [67, 0, 0, 0], atol=.5)

    def test_cross_weak_region_after_initialization(self):
        self.samples([0]*4, count=60)
        for i in range(1, 151):
            self.samples([.6*i, 0, 0, 0], [60, 0, 0, 0])
        self.samples([90, 0, 0, 0], count=50)
        self.assertTrue(self.f.valid)
        self.assertLess(self.f.lever[1], MIN_LEVER)
        self.assertAlmostEqual(np.degrees(self.f.angle[1]), 0., delta=.5)

    def test_gap_reseeds_from_gravity_and_rejects_double_scale(self):
        self.samples([0]*4, count=55)
        self.stamp += 300_000_000
        self.samples([15, 0, 0, 0])
        self.assertFalse(self.f.valid)
        self.samples([15, 0, 0, 0], count=60)
        self.assertAlmostEqual(np.degrees(self.f.angle[0]), 15., delta=.5)
        batch = np.column_stack((self.model.zero_gyro, self.model.zero_accel))
        batch[1, 3:] *= 2
        self.f.step(self.stamp + 10_000_000, batch)
        self.assertFalse(self.f.valid)

    def test_differential_zero_rate_bias(self):
        self.samples([0]*4, [.35, 0, 0, 0], count=250)
        self.assertAlmostEqual(np.degrees(self.f.bias[0]), .35, delta=.02)
        self.assertLess(max(abs(np.degrees(self.f.angle))), .1)

    def test_distal_dropout_keeps_upstream_and_recovers(self):
        sync = Synchronizer()
        data = np.column_stack((self.model.zero_gyro, self.model.zero_accel))
        f = ChainEKF(self.model.prefix(3))
        for t in range(1, 70):
            for j in range(3):
                pair = sync.push(j, t*10_000_000, data[j])
                if pair and len(pair[1]) == 3:
                    f.step(*pair)
        np.testing.assert_allclose(f.angle, np.zeros(3), atol=1e-8)
        self.assertIsNone(sync.push(3, 690_000_000, data[3]))
        for j in range(4):
            pair = sync.push(j, 700_000_000, data[j])
        np.testing.assert_allclose(pair[1], data)

    def test_interpolation_rejects_old_and_unbracketed_samples(self):
        s = Synchronizer()
        self.assertEqual(s.push(0, 0, np.zeros(6))[1].shape, (1, 6))
        for i in range(1, 4):
            self.assertIsNone(s.push(i, i*1000, np.full(6, i)))
        for i in range(2):
            self.assertIsNone(s.push(i, (10+i)*1000, np.full(6, 10+i)))
        t, frame = s.push(2, 12000, np.full(6, 12))
        self.assertEqual(t, 3000)
        np.testing.assert_allclose(frame, 3.)
        self.assertIsNone(s.push(3, 2999, np.full(6, -5)))
        self.assertIsNone(s.push(3, 200_000_000, np.zeros(6)))

    def test_clock_aligner_handles_board_skew_and_reboot_step(self):
        aligner = ClockAligner()
        base = 1_700_000_000 * NS
        # Board clock is 80 ms ahead of host, transport is 8 ms.
        aligned = []
        for k in range(20):
            board_t = base + k * 20_000_000 + 80_000_000
            recv_t = base + k * 20_000_000 + 8_000_000
            t, stepped = aligner.align(board_t, recv_t)
            self.assertFalse(stepped)
            self.assertIsNotNone(t)
            self.assertLessEqual(t, recv_t)
            aligned.append(t)
        # Hardware 20 ms dt is preserved exactly.
        for a, b in zip(aligned, aligned[1:]):
            self.assertEqual(b - a, 20_000_000)
        # Bogus pre-1970 or far-off stamp is rejected.
        self.assertEqual(aligner.align(0, base + NS), (None, False))
        self.assertEqual(aligner.align(base - 10 * NS, base + NS), (None, False))
        # Board reboots with a 120 ms offset shift -> detected as stepped.
        stepped_seen = False
        for k in range(20, 60):
            board_t = base + k * 20_000_000 - 40_000_000
            recv_t = base + k * 20_000_000 + 8_000_000
            _, stepped = aligner.align(board_t, recv_t)
            if stepped:
                stepped_seen = True
                break
        self.assertTrue(stepped_seen)

    def test_verified_mount_loads_orthogonal_rotations(self):
        root = Path(__file__).resolve().parents[4]
        verified = Geometry.load(
            root / 'ros2_ws/calibration/2026-11-30',
            root / 'simulation/models/manifest.json',
            root / 'ros2_ws/calibration/2026-11-30/imu_mount_verified.json',
        )
        for i in range(4):
            r = verified.mounts[i]
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-5)
            self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=5)
        f = ChainEKF(verified)
        batch = np.column_stack((verified.zero_gyro, verified.zero_accel))
        for k in range(1, 55):
            f.step(k * 20_000_000, batch)
        self.assertTrue(f.valid)
        np.testing.assert_allclose(np.degrees(f.angle), np.zeros(4), atol=0.5)
