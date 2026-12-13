import json
import time
import unittest
from math import isfinite, radians

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from finger_sim.pose_planner import PosePlanner


class TestPosePlannerCoordinated(unittest.TestCase):
    def setUp(self):
        rclpy.init(domain_id=192)
        self.addCleanup(rclpy.try_shutdown)
        self.probe = Node("pose_planner_test_probe")
        self.addCleanup(self.probe.destroy_node)

    def test_coordinated_planner_dispatches_all_finite_axes_together(self):
        planner = PosePlanner()
        self.addCleanup(planner.destroy_node)
        planner.coordinated = True
        planner.imu_chain = True

        dispatched = []
        plan_statuses = []
        self.probe.create_subscription(
            Float64MultiArray, "/finger/pose/target",
            lambda msg: dispatched.append(list(msg.data)), 10)
        self.probe.create_subscription(
            String, "/finger/pose/plan/status",
            lambda msg: plan_statuses.append(json.loads(msg.data)), 10)
        pose_status_pub = self.probe.create_publisher(String, "/finger/pose/status", 10)
        plan_pub = self.probe.create_publisher(Float64MultiArray, "/finger/pose/plan", 10)

        end = time.monotonic() + 2.0
        while time.monotonic() < end and (
            planner.target_pub.get_subscription_count() < 1
            or planner.status_pub.get_subscription_count() < 1
            or pose_status_pub.get_subscription_count() < 1
            or plan_pub.get_subscription_count() < 1
        ):
            rclpy.spin_once(planner, timeout_sec=0.01)
            rclpy.spin_once(self.probe, timeout_sec=0.01)

        # Feed fresh synchronized estimates (radians, bench FWD).
        now = time.time_ns()
        chain_msg = JointState(name=["J1", "J2", "J3", "J4"], position=[0.0, 0.0, 0.0, 0.0])
        chain_msg.header.stamp.sec, chain_msg.header.stamp.nanosec = divmod(now, 1_000_000_000)
        planner.on_chain(chain_msg)

        goal = [20.0, 15.0, 30.0, 25.0]
        plan_pub.publish(Float64MultiArray(data=goal))
        end = time.monotonic() + 1.5
        while time.monotonic() < end and not dispatched:
            rclpy.spin_once(planner, timeout_sec=0.01)
            rclpy.spin_once(self.probe, timeout_sec=0.01)

        self.assertEqual(len(dispatched), 1)
        self.assertTrue(all(isfinite(v) for v in dispatched[0]))
        self.assertEqual(dispatched[0], goal)
        self.assertTrue(planner.coordinated_active)

        pose_status_pub.publish(String(data=json.dumps({
            "state": "reached",
            "target_deg": goal,
        })))
        end = time.monotonic() + 1.5
        while time.monotonic() < end and planner.coordinated_active:
            rclpy.spin_once(planner, timeout_sec=0.01)
            rclpy.spin_once(self.probe, timeout_sec=0.01)

        self.assertFalse(planner.coordinated_active)
        self.assertTrue(any(r["state"] == "reached" for r in plan_statuses))
        self.assertEqual(planner.finished, 4)


if __name__ == "__main__":
    unittest.main()
