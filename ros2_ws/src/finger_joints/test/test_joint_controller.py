import json
from math import degrees, isfinite, isnan, radians
import time
from types import SimpleNamespace
import unittest

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from std_srvs.srv import Trigger

from finger_joints.joint_controller import (
    CHAIN_SETTLE_NS, CHAIN_STALE_NS, LAG, PID_SETTLE_NS, POSE_LEASE,
    JointController, PidGains, PidRegulator, inertial_calibration, parser, stamp_ns)
from finger_joints.pose_controller import PoseController


class JointControllerTest(unittest.TestCase):
    def setUp(self):
        rclpy.init(domain_id=191)
        self.addCleanup(rclpy.try_shutdown)
        self.probe = Node('controller_contract_test')
        self.addCleanup(self.probe.destroy_node)
        self.armed_pub = self.probe.create_publisher(Bool, '/finger/motors/armed', 10)
        self.fault_pub = self.probe.create_publisher(Bool, '/finger/motors/fault', 10)
        self.estimate_pubs = [
            self.probe.create_publisher(JointState, f'/finger/j{joint}/estimate', 5)
            for joint in range(1, 5)]

    def controller(self, joint, travel, sign=1., *, imu_chain=False):
        if imu_chain:
            cal = SimpleNamespace(joint=joint, motor_sign=sign)
        else:
            cal = SimpleNamespace(joint=joint, imu_links=tuple(range(max(1, joint - 1), joint + 1)),
                                  axis=np.array([0., 1., 0.]), child_bias=np.zeros(3),
                                  parent_bias=np.zeros(3), parent_gravity=np.array([1., 0., 0.]),
                                  forward_motor_sign=sign, motor_sign=sign)
        node = JointController(cal, travel, imu_chain=imu_chain)
        if travel is not None:
            for timer in node.timers:
                timer.cancel()
        self.addCleanup(node.destroy_node)
        return node

    def spin_until(self, controller, predicate, timeout=1.5):
        end = time.monotonic() + timeout
        while time.monotonic() < end and not predicate():
            rclpy.spin_once(controller, timeout_sec=.01)
            rclpy.spin_once(self.probe, timeout_sec=.01)
        self.assertTrue(predicate())

    def spin_for(self, controller, duration=.15):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            rclpy.spin_once(controller, timeout_sec=.01)
            rclpy.spin_once(self.probe, timeout_sec=.01)

    def set_motion(self, controller, armed=True, fault=False):
        self.spin_until(controller, lambda: self.armed_pub.get_subscription_count() == 1
                        and self.fault_pub.get_subscription_count() == 1)
        self.armed_pub.publish(Bool(data=armed))
        self.fault_pub.publish(Bool(data=fault))
        self.spin_until(controller, lambda: controller.motion_enabled() == (armed and not fault))

    def setpoint_sinks(self):
        sinks = [[] for _ in range(4)]
        for sink in sinks:
            self.probe.create_subscription(
                JointState, '/finger/pose/setpoint',
                lambda msg, sink=sink: sink.append(msg), 10)
        return sinks

    @staticmethod
    def finite_setpoints(sinks):
        return [message for sink in sinks for message in sink
                if any(isfinite(value) for value in message.position)]

    @staticmethod
    def dispatched(sinks):
        return all(any(any(isfinite(value) for value in message.position)
                       for message in sink) for sink in sinks)

    def pose_setup(self, travel):
        sinks = self.setpoint_sinks()
        statuses, arms = [], []
        self.probe.create_subscription(
            String, '/finger/pose/status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        self.probe.create_subscription(Bool, '/finger/arm',
                                       lambda msg: arms.append(msg.data), 10)
        target = self.probe.create_publisher(Float64MultiArray, '/finger/pose/target', 10)
        controller = PoseController(travel)
        self.addCleanup(controller.destroy_node)
        self.spin_until(controller, lambda: target.get_subscription_count() == 1
                        and controller.setpoints.get_subscription_count() == len(sinks)
                        and self.probe.count_publishers('/finger/arm') == 1
                        and all(pub.get_subscription_count() == 1
                                for pub in self.estimate_pubs))
        self.spin_for(controller, .05)
        return controller, target, statuses, arms, sinks

    def group_flags(self, controller, armed=False, fault=False):
        for _ in range(3):
            self.armed_pub.publish(Bool(data=armed))
            self.fault_pub.publish(Bool(data=fault))
            self.spin_for(controller, .05)

    def publish_estimates(self, controller, angles, ages=None):
        now = time.time_ns()
        for joint, angle in enumerate(angles, 1):
            if angle is None:
                continue
            age = 0. if ages is None else ages[joint - 1]
            message = JointState(name=[f'J{joint}'], position=[angle])
            stamp = now - int(age * 1e9)
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
            self.estimate_pubs[joint - 1].publish(message)
        self.spin_for(controller, .1)

    def feed(self, controller, angle, *, source='fused', vision_stamp=None):
        now = time.time_ns()
        controller.state.append((now, now, (0., 0., 0., 0.)))
        vision_stamp = now - LAG if vision_stamp is None else vision_stamp
        controller.feedback = (now - LAG, angle, 0., source)
        controller.raw_vision = (vision_stamp, angle, .04)
        controller.ekf.last_vision = vision_stamp
        return now

    def stationary(self, controller, angle):
        now = self.feed(controller, angle)
        stamp = now - LAG
        controller.ekf.last_motion = stamp - controller.ekf.SETTLE_NS - 300_000_000
        controller.rest_frames.extend((stamp - dt, angle) for dt in (200_000_000, 100_000_000, 0))

    def publish_chain(self, controller, publisher, angles, rates=None, stamp=None):
        message = JointState(name=['J1', 'J2', 'J3', 'J4'], position=list(angles),
                             velocity=[0.] * 4 if rates is None else list(rates))
        stamp = time.time_ns() if stamp is None else stamp
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
        publisher.publish(message)
        controller.state.append((stamp, time.time_ns(), (0., 0., 0., 0.)))
        self.spin_for(controller, .05)
        return stamp

    def settled_chain(self, controller):
        controller.chain_rest_since = controller.chain[0] - CHAIN_SETTLE_NS - 1

    def wait_state(self, controller, statuses, state, start=0, timeout=1.5):
        self.spin_until(controller, lambda: any(
            record['state'] == state for record in statuses[start:]), timeout)

    def test_group_target_arms_only_after_validation_then_dispatches_when_armed(self):
        controller, target, statuses, arms, sinks = self.pose_setup(
            [(-90., 90.), (-10., 70.), (0., 45.), (0., 45.)])
        self.group_flags(controller)

        target.publish(Float64MultiArray(data=[10., 5., 99., 20.]))
        self.wait_state(controller, statuses, 'rejected')
        self.assertEqual(arms, [])
        self.assertEqual(self.finite_setpoints(sinks), [])

        target.publish(Float64MultiArray(data=[float('nan')] * 4))
        self.spin_until(controller, lambda: len(statuses) >= 2)
        self.assertEqual(statuses[-1]['state'], 'released')
        self.assertEqual(arms, [])
        self.assertEqual(self.finite_setpoints(sinks), [])

        angles = [radians(2.), radians(-3.), radians(7.), radians(1.)]
        self.publish_estimates(controller, angles)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'arming')
        self.publish_estimates(controller, angles)
        self.spin_until(controller, lambda: arms == [True])
        self.spin_for(controller, .1)
        self.assertEqual(self.finite_setpoints(sinks), [])
        self.assertNotIn('accepted', [record['state'] for record in statuses])

        self.publish_estimates(controller, angles)
        self.armed_pub.publish(Bool(data=True))
        self.fault_pub.publish(Bool(data=False))
        self.spin_until(controller, lambda: self.dispatched(sinks))
        self.wait_state(controller, statuses, 'accepted')
        accepted = next(record for record in statuses if record['state'] == 'accepted')
        for actual, expected in zip(accepted['start_deg'], (2., -3., 7., 1.)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(accepted['delta_deg'], (8., 8., 13., 19.)):
            self.assertAlmostEqual(actual, expected)
        first = [next(message for message in sink
                      if any(isfinite(value) for value in message.position))
                 for sink in sinks]
        self.assertEqual(len({stamp_ns(message) for message in first}), 1)
        for message in first:
            self.assertAlmostEqual(message.position[0], radians(10.))
            self.assertTrue(all(isnan(message.position[i]) for i in range(1, 4)))
        self.assertEqual(arms, [True])
        self.assertTrue(all(stamp_ns(message) == stamp_ns(first[0])
                            and np.allclose(message.position, first[0].position, equal_nan=True)
                            for message in self.finite_setpoints(sinks)))

    def test_read_only_group_target_does_not_arm(self):
        controller, target, statuses, arms, sinks = self.pose_setup([None] * 4)
        self.group_flags(controller)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'rejected')
        self.assertIn('outside configured travel', statuses[-1]['message'])
        self.spin_for(controller, .1)
        self.assertEqual(arms, [])
        self.assertEqual(self.finite_setpoints(sinks), [])

    def test_faulted_group_target_does_not_arm_and_healthy_request_recovers(self):
        controller, target, statuses, arms, sinks = self.pose_setup(
            [(-90., 90.), (-10., 70.), (0., 45.), (0., 45.)])
        self.group_flags(controller, fault=True)
        angles = [radians(2.), radians(-3.), radians(7.), radians(1.)]
        self.publish_estimates(controller, angles)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'rejected')
        self.assertEqual(arms, [])
        self.assertEqual(self.finite_setpoints(sinks), [])

        self.group_flags(controller, fault=False)
        self.publish_estimates(controller, angles)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'arming')
        self.publish_estimates(controller, angles)
        self.spin_until(controller, lambda: arms == [True])
        self.publish_estimates(controller, angles)
        self.armed_pub.publish(Bool(data=True))
        self.fault_pub.publish(Bool(data=False))
        self.spin_until(controller, lambda: self.dispatched(sinks))
        self.wait_state(controller, statuses, 'accepted')

    def test_manual_stop_cancels_pending_arm_without_dispatch(self):
        controller, target, statuses, arms, sinks = self.pose_setup(
            [(-90., 90.), (-10., 70.), (0., 45.), (0., 45.)])
        requests = []

        def stop(request, response):
            requests.append(request)
            response.success = True
            response.message = 'stopped'
            return response

        self.probe.create_service(Trigger, '/finger/stop', stop)
        self.spin_until(controller, lambda: controller.stop_client.service_is_ready())
        self.group_flags(controller)
        angles = [radians(2.), radians(-3.), radians(7.), radians(1.)]
        self.publish_estimates(controller, angles)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'arming')
        self.publish_estimates(controller, angles)
        self.spin_until(controller, lambda: arms == [True])
        self.spin_for(controller, .05)

        stop_pub = self.probe.create_publisher(Bool, '/finger/pose/stop', 10)
        self.spin_until(controller, lambda: stop_pub.get_subscription_count() == 1)
        stop_pub.publish(Bool(data=True))
        self.spin_until(controller, lambda: requests)
        self.wait_state(controller, statuses, 'stopped')

        self.armed_pub.publish(Bool(data=True))
        self.fault_pub.publish(Bool(data=False))
        self.spin_for(controller, .2)
        self.assertEqual(arms, [True])
        self.assertEqual(self.finite_setpoints(sinks), [])
        self.assertNotIn('accepted', [record['state'] for record in statuses])

    def test_release_cancels_pending_arm_and_new_request_arms_again(self):
        controller, target, statuses, arms, sinks = self.pose_setup(
            [(-90., 90.), (-10., 70.), (0., 45.), (0., 45.)])
        self.group_flags(controller)
        angles = [radians(2.), radians(-3.), radians(7.), radians(1.)]
        self.publish_estimates(controller, angles)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'arming')
        self.publish_estimates(controller, angles)
        self.spin_until(controller, lambda: arms == [True])

        mark = len(statuses)
        target.publish(Float64MultiArray(data=[float('nan')] * 4))
        self.wait_state(controller, statuses, 'released', mark)
        self.armed_pub.publish(Bool(data=True))
        self.fault_pub.publish(Bool(data=False))
        self.spin_for(controller, .2)
        self.assertEqual(self.finite_setpoints(sinks), [])
        self.assertNotIn('accepted', [record['state'] for record in statuses])

        self.group_flags(controller, armed=False, fault=False)
        self.publish_estimates(controller, angles)
        mark = len(statuses)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'arming', mark)
        self.publish_estimates(controller, angles)
        self.spin_until(controller, lambda: arms == [True, True])
        self.publish_estimates(controller, angles)
        self.armed_pub.publish(Bool(data=True))
        self.fault_pub.publish(Bool(data=False))
        self.spin_until(controller, lambda: self.dispatched(sinks))
        self.wait_state(controller, statuses, 'accepted', mark)
        self.assertEqual(self.finite_setpoints(sinks)[0].position[0], radians(10.))

    def test_pending_arm_expires_without_confirmation(self):
        controller, target, statuses, arms, sinks = self.pose_setup(
            [(-90., 90.), (-10., 70.), (0., 45.), (0., 45.)])
        self.group_flags(controller)
        angles = [radians(2.), radians(-3.), radians(7.), radians(1.)]
        self.publish_estimates(controller, angles)
        mark = len(statuses)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'arming', mark)
        self.publish_estimates(controller, angles)
        self.spin_until(controller, lambda: arms == [True])
        self.wait_state(controller, statuses, 'rejected', mark, timeout=3.4)

        self.armed_pub.publish(Bool(data=True))
        self.fault_pub.publish(Bool(data=False))
        self.spin_for(controller, .2)
        self.assertEqual(arms, [True])
        self.assertEqual(self.finite_setpoints(sinks), [])
        self.assertNotIn('accepted', [record['state'] for record in statuses])

    def test_late_result_subscriber_sees_rejected_pending_arm_diagnosis(self):
        controller, target, statuses, arms, sinks = self.pose_setup(
            [(-90., 90.), (-10., 70.), (0., 45.), (0., 45.)])
        self.group_flags(controller)
        angles = [radians(3.), radians(-4.), radians(8.), radians(2.)]
        self.publish_estimates(controller, angles)
        mark = len(statuses)
        target.publish(Float64MultiArray(data=[10., float('nan'), 20., 20.]))
        self.wait_state(controller, statuses, 'arming', mark)
        self.spin_until(controller, lambda: arms == [True])
        end = time.monotonic() + 3.4
        while time.monotonic() < end and not any(
                record['state'] == 'rejected' for record in statuses[mark:]):
            self.publish_estimates(controller, angles)
        self.wait_state(controller, statuses, 'rejected', mark, timeout=.5)
        self.assertEqual(self.finite_setpoints(sinks), [])

        # Arming must not replace the retained terminal record.
        self.group_flags(controller)
        self.publish_estimates(controller, angles)
        mark = len(statuses)
        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'arming', mark)

        results = []
        self.probe.create_subscription(
            String, '/finger/pose/result',
            lambda msg: results.append(json.loads(msg.data)),
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.spin_until(controller, lambda: results)
        result = results[-1]
        self.assertEqual(result['state'], 'rejected')
        self.assertIn('timed out', result['message'])
        self.assertEqual(result['target_deg'], [10., None, 20., 20.])
        self.assertEqual(result['results']['J2']['state'], 'skipped')
        for name, target_deg, estimate in zip(
                ('J1', 'J3', 'J4'), (10., 20., 20.), (angles[0], angles[2], angles[3])):
            axis = result['results'][name]
            self.assertEqual(axis['state'], 'not_dispatched')
            self.assertAlmostEqual(axis['estimate_deg'], degrees(estimate), delta=.1)
            self.assertAlmostEqual(axis['error_deg'], target_deg - degrees(estimate), delta=.1)
        self.assertTrue(arms and all(arms))

    def test_missing_or_stale_estimates_do_not_arm_and_state_reports_nan(self):
        controller, target, statuses, arms, sinks = self.pose_setup(
            [(-90., 90.), (-10., 70.), (0., 45.), (0., 45.)])
        states = []
        self.probe.create_subscription(JointState, '/finger/pose/state', states.append, 5)
        self.spin_until(controller, lambda: states)
        self.group_flags(controller)
        self.publish_estimates(controller, [radians(2.), None, radians(7.), radians(1.)],
                               ages=[0., 0., 0., 2.])
        self.spin_until(controller, lambda: any(
            list(message.name) == ['J1', 'J2', 'J3', 'J4']
            and all(isnan(value) for value in message.position[1::2])
            and abs(message.position[0] - radians(2.)) < 1e-9
            and abs(message.position[2] - radians(7.)) < 1e-9
            for message in states))

        target.publish(Float64MultiArray(data=[10., 5., 20., 20.]))
        self.wait_state(controller, statuses, 'rejected')
        self.assertIn('fresh angle estimate', statuses[-1]['message'])
        self.assertEqual(arms, [])
        self.assertEqual(self.finite_setpoints(sinks), [])

    def test_j1_fixed_base_needs_no_nonexistent_imu(self):
        j1 = self.controller(1, (0., radians(94)))
        self.assertTrue(j1.parent_ok(time.time_ns()))
        self.assertEqual(j1.count_subscribers('/finger/imu/link0'), 0)
        self.assertEqual(j1.count_subscribers('/finger/imu/link1'), 1)

    def test_target_requires_fresh_arming_and_nan_clears_it(self):
        controller = self.controller(3, (0., radians(98)))
        events = []
        self.probe.create_subscription(String, '/finger/j3/target_status',
                                       lambda msg: events.append(json.loads(msg.data)), 10)
        publisher = self.probe.create_publisher(Float64, '/finger/j3/target_deg', 10)
        self.spin_until(controller, lambda: publisher.get_subscription_count()
                        and controller.result.get_subscription_count())
        for i, (target, state) in enumerate(((90., 'rejected'), (99., 'rejected'),
                                              (90., 'accepted'), (float('nan'), 'held')), 1):
            if i == 2:
                self.set_motion(controller)
            publisher.publish(Float64(data=target))
            self.spin_until(controller, lambda i=i: len(events) == i)
            self.assertEqual(events[-1]['state'], state)
        self.assertIsNone(controller.target_rad)

    def test_50hz_stream_reports_missing_data_then_optical_during_parent_motion(self):
        controller = self.controller(3, None)
        published = []
        self.probe.create_subscription(JointState, '/finger/j3/estimate', published.append, 20)
        self.spin_until(controller, lambda: len(published) >= 8)
        self.assertTrue(all(isnan(msg.position[0]) for msg in published))
        elapsed = (stamp_ns(published[-1]) - stamp_ns(published[0])) / 1e9
        self.assertAlmostEqual(elapsed / (len(published) - 1), .02, delta=.008)

        stamp = time.time_ns() - LAG + 20_000_000
        controller.queue(stamp, 2, (np.array([0., 1., 0.]), np.array([0., 0., 9.81])))
        controller.queue(stamp, 5, (.2, .04))
        self.spin_until(controller, lambda: stamp_ns(published[-1]) == stamp)
        self.assertEqual(published[-1].position[0], .2)
        self.assertTrue(isnan(published[-1].velocity[0]))
        self.spin_until(controller, lambda: isnan(published[-1].position[0]))

    def test_absolute_goal_reaches_without_holding_then_drifted_goal_is_accepted(self):
        self.check_absolute_goal('drift')

    def test_absolute_goal_after_rearm_is_accepted(self):
        self.check_absolute_goal('rearm')

    def check_absolute_goal(self, mode):
        controller = self.controller(3, (0., radians(98)), sign=-1.)
        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J3', lambda msg: motors.append(msg.data), 10)
        self.probe.create_subscription(
            String, '/finger/j3/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        target_pub = self.probe.create_publisher(Float64, '/finger/j3/target_deg', 10)
        self.spin_until(controller, lambda: controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1
                        and target_pub.get_subscription_count() == 1)
        self.set_motion(controller)
        target_pub.publish(Float64(data=15.))
        self.spin_until(controller, lambda: controller.target_rad is not None)
        self.assertAlmostEqual(controller.target_rad, radians(15))

        self.stationary(controller, radians(7))
        controller.control()
        self.spin_until(controller, lambda: bool(motors))
        self.assertLess(motors[-1], 0.)  # FWD motion with a negative motor sign

        self.feed(controller, radians(15))
        controller.control()
        self.spin_until(controller, lambda: len(motors) >= 2 and isnan(motors[-1]))
        self.assertIsNotNone(controller.target_rad)
        self.stationary(controller, radians(15))
        controller.control()
        self.assertIsNone(controller.target_rad)
        self.spin_until(controller, lambda: any(r['state'] == 'reached' for r in statuses))
        released = len(motors)
        for _ in range(3):
            controller.control()
            rclpy.spin_once(controller, timeout_sec=.01)
            rclpy.spin_once(self.probe, timeout_sec=.01)
        self.assertEqual(len(motors), released)  # arrival releases and stops driving

        if mode == 'drift':
            self.stationary(controller, radians(5))
            target_pub.publish(Float64(data=15.))
            self.spin_until(controller, lambda: controller.target_rad is not None)
            self.assertGreater(controller.direct_deadline, time.monotonic())
            controller.control()
            self.spin_until(controller, lambda: len(motors) > released)
            self.assertLess(motors[-1], 0.)
        else:
            self.set_motion(controller, armed=False)
            before = len(statuses)
            target_pub.publish(Float64(data=15.))
            self.spin_until(controller, lambda: len(statuses) > before)
            self.assertEqual(statuses[-1]['state'], 'rejected')
            self.assertIsNone(controller.target_rad)
            self.set_motion(controller, armed=True)
            target_pub.publish(Float64(data=15.))
            self.spin_until(controller, lambda: controller.target_rad is not None)
            self.assertAlmostEqual(controller.target_rad, radians(15))

    def test_arrival_uses_imu_when_vision_is_stale(self):
        controller = self.controller(3, (0., radians(98)), sign=-1.)
        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J3', lambda msg: motors.append(msg.data), 10)
        self.probe.create_subscription(
            String, '/finger/j3/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        target_pub = self.probe.create_publisher(Float64, '/finger/j3/target_deg', 10)
        self.spin_until(controller, lambda: controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1
                        and target_pub.get_subscription_count() == 1)
        self.set_motion(controller)
        target_pub.publish(Float64(data=15.))
        self.spin_until(controller, lambda: controller.target_rad is not None)

        self.stationary(controller, radians(10.))
        controller.control()
        self.spin_until(controller, lambda: bool(motors))
        self.assertEqual(motors[-1], -1.)
        self.assertTrue(controller.driving)

        # Tolerance reached while the gyro is still moving: release now, but
        # do not claim arrival before a settled post-motion observation.
        self.feed(controller, radians(15.))
        controller.control()
        self.spin_until(controller, lambda: motors and isnan(motors[-1])
                        and any(r['state'] == 'blocked' for r in statuses))
        self.assertFalse(controller.driving)
        self.assertEqual(controller.target_rad, radians(15))
        self.assertNotIn('reached', [r['state'] for r in statuses])
        self.assertIn('stationary', statuses[-1]['message'])

        # Coasting out of tolerance must not restart the motor every tick.
        released = len(motors)
        self.feed(controller, radians(18.))
        for _ in range(3):
            controller.control()
            rclpy.spin_once(controller, timeout_sec=.01)
            rclpy.spin_once(self.probe, timeout_sec=.01)
        self.assertEqual(len(motors), released)
        self.assertFalse(controller.driving)
        self.assertNotIn('reached', [r['state'] for r in statuses])

        # Settled gyro: arrival is confirmed from the IMU even though the
        # freshest tag predates the stop.  AprilTag is optional, not a gate.
        settle_at = time.time_ns() - 100_000_000
        controller.ekf.last_motion = settle_at - controller.ekf.SETTLE_NS
        self.feed(controller, radians(15.), vision_stamp=settle_at - 100_000_000)
        controller.control()
        self.spin_until(controller, lambda: any(
            r['state'] == 'reached' for r in statuses))
        self.assertIsNone(controller.target_rad)
        self.assertEqual(len(motors), released)

    def test_coasting_after_release_holds_until_settled_then_recovers(self):
        controller = self.controller(4, (0., radians(45)))
        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J4', lambda msg: motors.append(msg.data), 10)
        self.probe.create_subscription(
            String, '/finger/j4/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        target_pub = self.probe.create_publisher(Float64, '/finger/j4/target_deg', 10)
        self.spin_until(controller, lambda: controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1
                        and target_pub.get_subscription_count() == 1)
        self.set_motion(controller)
        target_pub.publish(Float64(data=30.))
        self.spin_until(controller, lambda: controller.target_rad is not None)

        self.stationary(controller, radians(20.))
        controller.control()
        self.spin_until(controller, lambda: bool(motors))
        self.assertEqual(motors[-1], 1.)

        self.feed(controller, radians(30.))
        controller.control()
        self.spin_until(controller, lambda: motors and isnan(motors[-1]))
        released = len(motors)

        # An intervening delayed frame trips the disagreement gate without
        # cancelling the wait for the motor to settle.
        self.feed(controller, radians(34.))
        controller.raw_vision = (time.time_ns() - LAG, radians(10.), .04)
        controller.control()
        # Four degrees out and still coasting: hold the release.
        self.feed(controller, radians(34.))
        for _ in range(3):
            controller.control()
            rclpy.spin_once(controller, timeout_sec=.01)
            rclpy.spin_once(self.probe, timeout_sec=.01)
        self.assertEqual(len(motors), released)
        self.assertFalse(controller.driving)
        self.assertNotIn('reached', [r['state'] for r in statuses])

        # Once settled with post-motion vision, a genuine error resumes drive.
        self.stationary(controller, radians(34.))
        controller.control()
        self.spin_until(controller, lambda: len(motors) > released)
        self.assertEqual(motors[-1], -1.)  # 34 -> 30 requires reverse
        self.assertTrue(controller.driving)

    def test_optical_only_without_gyro_anchor_cannot_drive(self):
        controller = self.controller(4, (0., radians(45)))
        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J4', lambda msg: motors.append(msg.data), 10)
        self.probe.create_subscription(
            String, '/finger/j4/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        target_pub = self.probe.create_publisher(Float64, '/finger/j4/target_deg', 10)
        self.spin_until(controller, lambda: controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1
                        and target_pub.get_subscription_count() == 1)
        self.set_motion(controller)
        target_pub.publish(Float64(data=30.))
        self.spin_until(controller, lambda: controller.target_rad is not None)

        now = self.feed(controller, radians(20.), source='optical')
        controller.parent = (now - LAG - 1_000_000, True)  # quiet parent, no gyro anchor
        controller.control()
        self.spin_until(controller, lambda: any(r['state'] == 'blocked' for r in statuses))
        self.assertEqual(motors, [])
        self.assertIn('gyro anchor', statuses[-1]['message'])

        # Optical fallback can report pose but cannot start an IMU segment.
        controller.parent = (time.time_ns() - LAG, False)
        controller.control()
        self.assertFalse(controller.driving)

    def test_capture_alignment_and_missing_history(self):
        controller = self.controller(4, (0., radians(60)))
        self.set_motion(controller)
        controller.set_target(40., leased=False)
        self.stationary(controller, radians(20))
        controller.control()
        self.assertTrue(controller.driving)
        stamp = time.time_ns() - 250_000_000
        self.feed(controller, radians(27), vision_stamp=stamp)
        controller.raw_vision = (stamp, radians(12), .04)
        controller.capture_stamps.append(stamp)
        controller.angle_history.extend([(stamp - 10_000_000, radians(11)),
                                         (stamp + 10_000_000, radians(13))])
        self.assertAlmostEqual(controller.angle_at(stamp), radians(12))
        controller.control()
        self.assertTrue(controller.driving)  # current error 15°, at capture 0°
        controller.angle_history.clear()
        controller.control()
        self.assertFalse(controller.driving)
        self.assertEqual(controller.blocked[1], 'history')

    def test_unstamped_video_cannot_steer_or_extend_imu_segment(self):
        controller = self.controller(4, (0., radians(60)))
        self.set_motion(controller)
        controller.set_target(40., leased=False)
        self.stationary(controller, radians(10))
        controller.control()
        stamp = self.feed(controller, radians(16)) - LAG
        controller.raw_vision = (stamp, radians(1), .04)
        controller.control()
        self.assertTrue(controller.driving)
        self.feed(controller, radians(21))
        controller.control()
        self.assertFalse(controller.driving)
        self.assertEqual(controller.blocked[1], 'segment')
        self.stationary(controller, radians(22))
        controller.control()
        self.assertTrue(controller.driving)
        since, start, direction = controller.segment
        controller.segment = (since - 401_000_000, start, direction)
        controller.control()
        self.assertFalse(controller.driving)

    def test_aligned_large_error_still_stops_motion(self):
        controller = self.controller(4, (0., radians(60)))
        self.set_motion(controller)
        controller.set_target(40., leased=False)
        self.stationary(controller, radians(15))
        controller.control()
        stamp = self.feed(controller, radians(17)) - LAG
        controller.capture_stamps.append(stamp)
        controller.angle_history.append((stamp, radians(2)))
        controller.control()
        self.assertFalse(controller.driving)
        self.assertEqual(controller.blocked[1], 'disagreement')

    def test_pose_routes_one_absolute_group_and_rejects_unconfigured_axis(self):
        controller = PoseController([(-90., 90.), None, (-10., 70.), (0., 45.)])
        self.addCleanup(controller.destroy_node)
        sinks = self.setpoint_sinks()
        statuses = []
        self.probe.create_subscription(
            String, '/finger/pose/status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        target_pub = self.probe.create_publisher(Float64MultiArray, '/finger/pose/target', 10)
        self.spin_until(controller, lambda: controller.setpoints.get_subscription_count() == len(sinks)
                        and target_pub.get_subscription_count() == 1
                        and controller.status_pub.get_subscription_count() == 1
                        and all(pub.get_subscription_count() == 1 for pub in self.estimate_pubs))
        self.set_motion(controller)
        self.publish_estimates(controller, [0., None, radians(10.), radians(5.)])
        target_pub.publish(Float64MultiArray(data=[10., float('nan'), 30., 20.]))
        self.spin_until(controller, lambda: all(sinks))
        first = [sink[0] for sink in sinks]
        command_id = stamp_ns(first[0])
        self.assertEqual(command_id, controller.last_id)
        for message in first:
            self.assertEqual(list(message.name), ['J1', 'J2', 'J3', 'J4'])
            self.assertAlmostEqual(message.position[0], radians(10.))
            self.assertTrue(isnan(message.position[1]))
            self.assertTrue(isnan(message.position[2]))
            self.assertTrue(isnan(message.position[3]))
            self.assertEqual(stamp_ns(message), command_id)
        self.spin_until(controller, lambda: sum(
            record['state'] == 'accepted' for record in statuses) == 1)

        before = len(statuses)
        target_pub.publish(Float64MultiArray(data=[15., 1., float('nan'), 20.]))
        self.spin_until(controller, lambda: any(
            r['state'] == 'rejected' for r in statuses[before:]))
        self.assertEqual(controller.last_id, command_id)
        self.assertIsNotNone(controller.active)

    def test_pose_completion_requires_matching_command_ids_and_finish_never_stops(self):
        controller = PoseController([(-90., 90.), (-10., 30.), (0., 90.), (-90., 90.)])
        self.addCleanup(controller.destroy_node)
        sinks = self.setpoint_sinks()
        statuses, stop_requests = [], []

        def stop(request, response):
            stop_requests.append(request)
            response.success = True
            response.message = 'stopped'
            return response

        self.probe.create_service(Trigger, '/finger/stop', stop)
        self.probe.create_subscription(
            String, '/finger/pose/status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        target_pub = self.probe.create_publisher(Float64MultiArray, '/finger/pose/target', 10)
        status_pubs = [self.probe.create_publisher(String, f'/finger/j{j}/target_status', 10)
                       for j in range(1, 5)]
        self.spin_until(controller, lambda: controller.setpoints.get_subscription_count() == len(sinks)
                        and controller.stop_client.service_is_ready()
                        and all(pub.get_subscription_count() == 1 for pub in status_pubs)
                        and target_pub.get_subscription_count() == 1
                        and controller.status_pub.get_subscription_count() == 1
                        and all(pub.get_subscription_count() == 1 for pub in self.estimate_pubs))
        self.set_motion(controller)
        self.publish_estimates(controller, [0., 0., radians(10.), radians(-5.)])
        target_pub.publish(Float64MultiArray(data=[10., 0., 20., -5.]))
        self.spin_until(controller, lambda: all(sinks))
        command_id = controller.last_id
        self.assertEqual(stamp_ns(sinks[0][0]), command_id)

        status_pubs[0].publish(String(data=json.dumps(
            {"joint": "J1", "state": "reached", "command_id": command_id - 1,
             "estimate_deg": 10.0})))
        self.spin_for(controller)
        self.assertEqual(controller.results, {})
        for index in range(3):
            status_pubs[index].publish(String(data=json.dumps(
                {"joint": f"J{index + 1}", "state": "reached",
                 "command_id": command_id, "estimate_deg": 0.0})))
        self.spin_until(controller, lambda: len(controller.results) == 3)
        self.assertIsNotNone(controller.active)
        self.assertEqual(stop_requests, [])
        status_pubs[3].publish(String(data=json.dumps(
            {"joint": "J4", "state": "reached", "command_id": command_id,
             "estimate_deg": -5.0})))
        self.spin_until(controller, lambda: controller.active is None)
        self.spin_until(controller, lambda: any(r['state'] == 'reached' for r in statuses))
        self.assertEqual(stop_requests, [])
        self.spin_until(controller, lambda: all(
            sink and all(isnan(v) for v in sink[-1].position) for sink in sinks))

        self.set_motion(controller)
        self.publish_estimates(controller, [0., 0., radians(10.), radians(-5.)])
        target_pub.publish(Float64MultiArray(data=[5., 0., 5., 5.]))
        self.spin_until(controller, lambda: controller.active is not None)
        self.set_motion(controller, armed=False)
        self.spin_until(controller, lambda: controller.active is None
                        and any(r['state'] == 'interrupted' for r in statuses))
        self.assertEqual(stop_requests, [])
        self.spin_until(controller, lambda: all(
            sink and all(isnan(v) for v in sink[-1].position) for sink in sinks))

    def test_manual_stop_requests_firmware_service_and_releases_all_axes(self):
        controller = PoseController([None] * 4)
        self.addCleanup(controller.destroy_node)
        statuses, requests, releases = [], [], {j: [] for j in range(1, 5)}

        def stop(request, response):
            requests.append(request)
            response.success = True
            response.message = 'stopped'
            return response

        self.probe.create_service(Trigger, '/finger/stop', stop)
        self.probe.create_subscription(
            String, '/finger/pose/status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        for j in range(1, 5):
            self.probe.create_subscription(
                Float64, f'/finger/j{j}/target_deg',
                lambda msg, j=j: releases[j].append(msg.data), 10)
        setpoints = []
        self.probe.create_subscription(JointState, '/finger/pose/setpoint', setpoints.append, 10)
        stop_pub = self.probe.create_publisher(Bool, '/finger/pose/stop', 10)
        self.spin_until(controller, lambda: controller.stop_client.service_is_ready()
                        and all(pub.get_subscription_count() == 1 for pub in controller.release_pubs)
                        and stop_pub.get_subscription_count() == 1
                        and controller.status_pub.get_subscription_count() == 1)
        self.set_motion(controller)
        stop_pub.publish(Bool(data=False))
        self.spin_for(controller)
        self.assertEqual(requests, [])
        self.assertTrue(all(not values for values in releases.values()))

        stop_pub.publish(Bool(data=True))
        self.spin_until(controller, lambda: requests and any(
            record['state'] == 'stopped' for record in statuses))
        self.assertEqual(len(requests), 1)
        self.assertIsNone(controller.active)
        self.spin_until(controller, lambda: all(releases[j] for j in range(1, 5)))
        self.assertTrue(all(isnan(releases[j][-1]) for j in range(1, 5)))
        self.spin_until(controller, lambda: setpoints
                        and all(isnan(v) for v in setpoints[-1].position))

    def test_joint_releases_when_pose_lease_stops_renewing(self):
        controller = self.controller(3, (0., radians(98)))
        self.set_motion(controller)
        command_id = time.time_ns()
        command = JointState(name=['J1', 'J2', 'J3', 'J4'],
                             position=[float('nan'), float('nan'), radians(30), float('nan')])
        command.header.stamp.sec, command.header.stamp.nanosec = divmod(command_id, 1_000_000_000)
        controller.on_pose_target(command)
        self.assertAlmostEqual(controller.target_rad, radians(30))
        self.assertIsNotNone(controller.pose_deadline)
        controller.on_pose_target(command)
        self.assertAlmostEqual(controller.target_rad, radians(30))
        time.sleep(POSE_LEASE + .05)
        controller.control()
        self.assertIsNone(controller.target_rad)

    def test_inertial_mode_uses_only_chain_state_and_reports_imu_chain_source(self):
        estimates, diagnostics = [], []
        self.probe.create_subscription(JointState, '/finger/j3/estimate', estimates.append, 20)
        self.probe.create_subscription(DiagnosticArray, '/finger/j3/diagnostics',
                                       diagnostics.append, 20)
        controller = self.controller(3, None, imu_chain=True)
        publisher = self.probe.create_publisher(JointState, '/finger/imu_chain/state', 5)
        self.spin_until(controller, lambda: publisher.get_subscription_count() == 1
                        and controller.count_subscribers('/finger/imu_chain/state') == 1)
        for topic in ('/finger/imu/link2', '/finger/imu/link3',
                      '/finger/camera/camera_info', '/finger/camera/capture_stamp',
                      '/finger/tags'):
            self.assertEqual(controller.count_subscribers(topic), 0)

        stamp = time.time_ns() - 10_000_000
        self.publish_chain(controller, publisher, [0., 0., radians(7.), 0.],
                           [0., 0., radians(.4), 0.], stamp)
        self.spin_until(controller, lambda: any(
            abs(message.position[0] - radians(7.)) < 1e-9
            and abs(message.velocity[0] - radians(.4)) < 1e-9 and stamp_ns(message) == stamp
            for message in estimates))
        self.spin_until(controller, lambda: any(
            any(value.key == 'estimate_source' and value.value == 'imu_chain'
                for value in status.values)
            for message in diagnostics for status in message.status))

        self.publish_chain(controller, publisher, [0., 0., float('nan'), 0.],
                           [0., 0., float('nan'), 0.])
        self.spin_until(controller, lambda: isnan(estimates[-1].position[0])
                        and isnan(estimates[-1].velocity[0]))

    def test_inertial_drive_waits_for_settled_rest_and_keeps_segment_and_travel_gates(self):
        controller = self.controller(3, (0., radians(98)), sign=-1., imu_chain=True)
        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J3', lambda msg: motors.append(msg.data), 10)
        self.probe.create_subscription(
            String, '/finger/j3/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        publisher = self.probe.create_publisher(JointState, '/finger/imu_chain/state', 5)
        self.spin_until(controller, lambda: publisher.get_subscription_count() == 1
                        and controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1)
        self.set_motion(controller)
        controller.set_target(15., leased=False)

        # A single low-rate sample is not a settled interval, even at rest.
        self.publish_chain(controller, publisher, [0., 0., radians(7.), 0.])
        controller.control()
        self.assertEqual(motors, [])
        self.assertEqual(controller.blocked[1], 'settling')

        self.settled_chain(controller)
        controller.control()
        self.spin_until(controller, lambda: bool(motors))
        self.assertEqual(motors[-1], -1.)  # FWD motion with J3's negative motor sign
        self.assertTrue(controller.driving)

        # The angle segment bound still releases with a large remaining error.
        self.publish_chain(controller, publisher, [0., 0., radians(18.), 0.])
        controller.control()
        self.assertFalse(controller.driving)
        self.assertEqual(controller.blocked[1], 'segment')
        self.spin_until(controller, lambda: motors and isnan(motors[-1]))
        self.assertIsNotNone(controller.target_rad)

        # Resume only after a fresh settled interval, then trip the travel bound.
        self.publish_chain(controller, publisher, [0., 0., radians(18.), 0.])
        controller.control()
        self.assertEqual(controller.blocked[1], 'settling')
        self.settled_chain(controller)
        controller.control()
        self.spin_until(controller, lambda: len(motors) >= 3)
        self.assertEqual(motors[-1], 1.)  # reverse to 15 degrees
        self.assertTrue(controller.driving)

        self.publish_chain(controller, publisher, [0., 0., radians(-.1), 0.])
        controller.control()
        self.assertFalse(controller.driving)
        self.assertEqual(controller.blocked[1], 'travel_margin')

    def test_inertial_arrival_needs_low_rate_after_release(self):
        controller = self.controller(4, (0., radians(45)), imu_chain=True)
        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J4', lambda msg: motors.append(msg.data), 10)
        self.probe.create_subscription(
            String, '/finger/j4/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        publisher = self.probe.create_publisher(JointState, '/finger/imu_chain/state', 5)
        self.spin_until(controller, lambda: publisher.get_subscription_count() == 1
                        and controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1)
        self.set_motion(controller)
        controller.set_target(30., leased=False)

        self.publish_chain(controller, publisher, [0., 0., 0., radians(20.)])
        self.settled_chain(controller)
        controller.control()
        self.spin_until(controller, lambda: bool(motors))
        self.assertEqual(motors[-1], 1.)

        # Reaching tolerance while still moving releases without claiming arrival.
        self.publish_chain(controller, publisher, [0., 0., 0., radians(30.)],
                           [0., 0., 0., radians(20.)])
        controller.control()
        self.assertFalse(controller.driving)
        self.spin_until(controller, lambda: motors and isnan(motors[-1]))
        self.assertIsNotNone(controller.target_rad)
        self.assertNotIn('reached', [record['state'] for record in statuses])

        # A fresh low-rate sample alone is not enough; the interval must elapse.
        released = len(motors)
        self.publish_chain(controller, publisher, [0., 0., 0., radians(30.)])
        controller.control()
        self.assertEqual(controller.blocked[1], 'settling')
        self.assertEqual(len(motors), released)
        self.assertNotIn('reached', [record['state'] for record in statuses])

        self.settled_chain(controller)
        controller.control()
        self.assertIsNone(controller.target_rad)
        self.spin_until(controller, lambda: any(
            record['state'] == 'reached' for record in statuses))
        self.assertEqual(len(motors), released)

    def test_inertial_coasting_does_not_restart_before_settling(self):
        controller = self.controller(4, (0., radians(45)), imu_chain=True)
        motors = []
        self.probe.create_subscription(
            Float64, '/finger/motor/J4', lambda msg: motors.append(msg.data), 10)
        publisher = self.probe.create_publisher(JointState, '/finger/imu_chain/state', 5)
        self.spin_until(controller, lambda: publisher.get_subscription_count() == 1
                        and controller.motor.get_subscription_count() == 1)
        self.set_motion(controller)
        controller.set_target(30., leased=False)

        self.publish_chain(controller, publisher, [0., 0., 0., radians(20.)])
        self.settled_chain(controller)
        controller.control()
        self.spin_until(controller, lambda: bool(motors))
        self.assertTrue(controller.driving)

        self.publish_chain(controller, publisher, [0., 0., 0., radians(34.)],
                           [0., 0., 0., radians(10.)])
        controller.control()
        self.assertFalse(controller.driving)
        self.spin_until(controller, lambda: motors and isnan(motors[-1]))
        released = len(motors)

        for _ in range(3):
            controller.control()
            rclpy.spin_once(controller, timeout_sec=.01)
            rclpy.spin_once(self.probe, timeout_sec=.01)
        self.assertEqual(len(motors), released)
        self.assertFalse(controller.driving)

        self.publish_chain(controller, publisher, [0., 0., 0., radians(34.)])
        controller.control()
        self.assertEqual(len(motors), released)
        self.assertEqual(controller.blocked[1], 'settling')

        self.settled_chain(controller)
        controller.control()
        self.spin_until(controller, lambda: len(motors) > released)
        self.assertEqual(motors[-1], -1.)  # 34 -> 30 is reverse

    def test_inertial_stale_nan_and_fault_release(self):
        controller = self.controller(1, (0., radians(94)), imu_chain=True)
        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J1', lambda msg: motors.append(msg.data), 10)
        self.probe.create_subscription(
            String, '/finger/j1/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        publisher = self.probe.create_publisher(JointState, '/finger/imu_chain/state', 5)
        self.spin_until(controller, lambda: publisher.get_subscription_count() == 1
                        and controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1)
        self.set_motion(controller)
        controller.set_target(30., leased=False)

        self.publish_chain(controller, publisher, [radians(10.), 0., 0., 0.])
        self.settled_chain(controller)
        controller.control()
        self.spin_until(controller, lambda: bool(motors))
        self.assertTrue(controller.driving)

        controller.chain = (time.time_ns() - CHAIN_STALE_NS - 1, radians(10.), 0.)
        controller.control()
        self.assertFalse(controller.driving)
        self.spin_until(controller, lambda: motors and isnan(motors[-1]))
        self.assertEqual(controller.blocked[1], 'chain_stale')
        self.assertIsNotNone(controller.target_rad)

        self.publish_chain(controller, publisher, [float('nan'), 0., 0., 0.])
        controller.control()
        self.assertFalse(controller.driving)
        self.assertEqual(controller.blocked[1], 'chain_nan')
        self.assertIsNotNone(controller.target_rad)

        self.publish_chain(controller, publisher, [radians(10.), 0., 0., 0.])
        self.settled_chain(controller)
        controller.control()
        self.spin_until(controller, lambda: len(motors) >= 3)
        self.assertTrue(controller.driving)

        mark = len(statuses)
        self.armed_pub.publish(Bool(data=True))
        self.fault_pub.publish(Bool(data=True))
        self.spin_until(controller, lambda: not controller.motion_enabled()
                        and any(record['state'] == 'held' for record in statuses[mark:])
                        and motors and isnan(motors[-1]))
        self.assertIsNone(controller.target_rad)
        self.assertFalse(controller.driving)

    def test_inertial_calibration_reads_only_zero_motor_sign(self):
        self.assertEqual(inertial_calibration({}, 1).motor_sign, -1)
        self.assertEqual(inertial_calibration({}, 2).motor_sign, -1)
        self.assertEqual(inertial_calibration({}, 3).motor_sign, 1)
        self.assertEqual(inertial_calibration({}, 4).motor_sign, 1)
        self.assertEqual(inertial_calibration({'motor_sign': 1}, 1).motor_sign, 1)
        self.assertEqual(inertial_calibration({'motor_sign': -1}, 4).motor_sign, -1)
        with self.assertRaises(ValueError):
            inertial_calibration({'motor_sign': 0}, 3)

    def test_cli_imu_chain_is_opt_in_and_needs_no_trials(self):
        args = parser().parse_args(['--zero', 'zero.json'])
        self.assertFalse(args.imu_chain)
        self.assertIsNone(args.trial)
        self.assertEqual(args.control_mode, 'segment')
        args = parser().parse_args(['--zero', 'zero.json', '--imu-chain', '--control-mode', 'pid'])
        self.assertTrue(args.imu_chain)
        self.assertEqual(args.control_mode, 'pid')

    def test_pid_regulator_modulates_effort_coasts_early_and_resets(self):
        reg = PidRegulator(PidGains(kp=2.4, ki=0.4, kd=0.32, u_min=0.35))
        tol = radians(2.5)
        t = 1_000_000_000
        # Large positive error -> saturated +1.0
        u_big = reg.step(radians(40.), 0.0, t, tol)
        self.assertAlmostEqual(u_big, 1.0)
        # Smaller static error -> proportional effort between u_min and 1.0
        t += 20_000_000
        u_mid = reg.step(radians(12.), 0.0, t, tol)
        self.assertGreater(u_mid, 0.35)
        self.assertLess(u_mid, 1.0)
        # Approaching target fast -> derivative braking triggers early coast (0.0), never reverse-plugging
        t += 20_000_000
        u_coast = reg.step(radians(4.), radians(35.), t, tol)
        self.assertEqual(u_coast, 0.0)
        # Inside deadband -> 0.0
        t += 20_000_000
        self.assertEqual(reg.step(radians(1.5), 0.0, t, tol), 0.0)

    def test_pid_joint_controller_drives_continuously_without_segment_stops(self):
        controller = JointController(
            SimpleNamespace(joint=3, motor_sign=-1.), (0., radians(98)),
            imu_chain=True, control_mode='pid')
        for timer in controller.timers:
            timer.cancel()
        self.addCleanup(controller.destroy_node)

        motors, statuses = [], []
        self.probe.create_subscription(
            Float64, '/finger/motor/J3', lambda msg: motors.append(msg.data), 20)
        self.probe.create_subscription(
            String, '/finger/j3/target_status',
            lambda msg: statuses.append(json.loads(msg.data)), 10)
        publisher = self.probe.create_publisher(JointState, '/finger/imu_chain/state', 5)
        self.spin_until(controller, lambda: publisher.get_subscription_count() == 1
                        and controller.motor.get_subscription_count() == 1
                        and controller.result.get_subscription_count() == 1)
        self.set_motion(controller)
        controller.set_target(35., leased=False)

        # Should start moving immediately without needing 0.3s pre-start settling,
        # and keep driving continuously past >10 deg without segment stop gates.
        for deg in (0., 12., 22.):
            self.publish_chain(controller, publisher, [0., 0., radians(deg), 0.],
                               [0., 0., radians(20.), 0.])
            controller.control()
            self.spin_for(controller, .02)
            self.assertTrue(controller.driving)
            self.assertIsNone(controller.blocked)
        self.assertTrue(all(isfinite(m) and m < 0.0 for m in motors[-3:]))
        self.assertGreater(abs(motors[0]), abs(motors[-1]))  # effort tapers as error drops

        # Within tolerance and low rate for >= PID_SETTLE_NS -> releases and reports reached.
        self.publish_chain(controller, publisher, [0., 0., radians(34.5), 0.], [0.] * 4)
        controller.control()
        self.spin_for(controller, .02)
        self.assertFalse(controller.driving)
        self.assertTrue(isnan(motors[-1]))
        self.assertNotIn('reached', [r['state'] for r in statuses])
        time.sleep((PID_SETTLE_NS / 1e9) + 0.02)
        self.publish_chain(controller, publisher, [0., 0., radians(34.6), 0.], [0.] * 4)
        controller.control()
        self.spin_until(controller, lambda: any(r['state'] == 'reached' for r in statuses))

    def test_coordinated_pose_and_pid_drive_all_four_axes_simultaneously(self):
        travel_deg = [(-90., 90.), (-10., 30.), (0., 90.), (-90., 90.)]
        travel_rad = [(radians(lo), radians(hi)) for lo, hi in travel_deg]
        pose = PoseController(travel_deg, coordinated=True)
        self.addCleanup(pose.destroy_node)

        signs = (-1., -1., 1., 1.)
        joints = []
        for idx, (bounds, sign) in enumerate(zip(travel_rad, signs), 1):
            jc = JointController(
                SimpleNamespace(joint=idx, motor_sign=sign), bounds,
                imu_chain=True, control_mode='pid')
            for timer in jc.timers:
                timer.cancel()
            self.addCleanup(jc.destroy_node)
            joints.append(jc)

        cmds = {j: float('nan') for j in range(1, 5)}
        motor_hist = {j: [] for j in range(1, 5)}
        for j in range(1, 5):
            self.probe.create_subscription(
                Float64, f'/finger/motor/J{j}',
                lambda msg, j=j: (cmds.__setitem__(j, msg.data), motor_hist[j].append(msg.data)), 20)
        pose_statuses = []
        self.probe.create_subscription(
            String, '/finger/pose/status', lambda msg: pose_statuses.append(json.loads(msg.data)), 10)
        chain_pub = self.probe.create_publisher(JointState, '/finger/imu_chain/state', 5)
        target_pub = self.probe.create_publisher(Float64MultiArray, '/finger/pose/target', 10)
        stream_pub = self.probe.create_publisher(Float64MultiArray, '/finger/pose/stream', 10)

        nodes = [pose, *joints]
        end = time.monotonic() + 2.0
        while time.monotonic() < end and (
            pose.setpoints.get_subscription_count() < 4
            or chain_pub.get_subscription_count() < 4
            or target_pub.get_subscription_count() < 1
            or stream_pub.get_subscription_count() < 1
            or any(jc.out.get_subscription_count() < 1 for jc in joints)
            or any(jc.result.get_subscription_count() < 1 for jc in joints)
        ):
            for n in nodes:
                rclpy.spin_once(n, timeout_sec=.005)
            rclpy.spin_once(self.probe, timeout_sec=.005)

        for _ in range(3):
            self.armed_pub.publish(Bool(data=True))
            self.fault_pub.publish(Bool(data=False))
            for n in nodes:
                rclpy.spin_once(n, timeout_sec=.005)
            rclpy.spin_once(self.probe, timeout_sec=.005)

        q = np.zeros(4)
        dq = np.zeros(4)

        def pump(rounds=2):
            for _ in range(rounds):
                for n in nodes:
                    rclpy.spin_once(n, timeout_sec=.002)
                rclpy.spin_once(self.probe, timeout_sec=.002)

        def step_plant(dt=0.02, pause_s=0.0):
            now_ns = time.time_ns()
            self.armed_pub.publish(Bool(data=True))
            self.fault_pub.publish(Bool(data=False))
            msg = JointState(name=['J1', 'J2', 'J3', 'J4'], position=q.tolist(), velocity=dq.tolist())
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(now_ns, 1_000_000_000)
            chain_pub.publish(msg)
            pump(2)
            for jc in joints:
                jc.state.append((now_ns, now_ns, (0., 0., 0., 0.)))
                jc.tick()
            pump(2)
            pose.tick()
            pump(2)
            for jc in joints:
                jc.control()
            pump(2)
            if pause_s > 0.0:
                time.sleep(pause_s)
            # First-order velocity response plant with realistic sign polarity
            for i in range(4):
                u = cmds[i + 1]
                eff = 0.0 if isnan(u) else signs[i] * u
                target_vel = eff * radians(45.0)
                dq[i] += (target_vel - dq[i]) * min(1.0, dt / 0.08)
                q[i] += dq[i] * dt

        goal = [20., 15., 30., 25.]
        end = time.monotonic() + 2.0
        while time.monotonic() < end and (
            not pose.motion_enabled() or pose.plan(goal)[1] is not None
        ):
            step_plant()
        self.assertIsNone(pose.plan(goal)[1])
        self.assertTrue(pose.motion_enabled())
        target_pub.publish(Float64MultiArray(data=goal))

        # After 3 control ticks (~60 ms), ALL 4 joints must be driving simultaneously!
        for _ in range(3):
            step_plant()
        self.assertTrue(all(jc.driving for jc in joints), f"Expected all 4 driving simultaneously, got {[jc.driving for jc in joints]}")

        # Closed-loop PID brings all 4 axes to [20, 15, 30, 25] -> PoseController finishes reached.
        for _ in range(140):
            near = all(abs(degrees(q[i]) - goal[i]) <= 2.5 for i in range(4))
            step_plant(pause_s=0.025 if near else 0.0)
            if pose.active is None and any(r['state'] == 'reached' for r in pose_statuses):
                break
        self.assertIsNone(pose.active)
        self.assertTrue(any(r['state'] == 'reached' for r in pose_statuses))
        for actual, want in zip(np.degrees(q), goal):
            self.assertAlmostEqual(actual, want, delta=3.0)

        # Now verify /finger/pose/stream updates all 4 targets seamlessly while moving.
        stream_pub.publish(Float64MultiArray(data=[5., 0., 10., 5.]))
        for _ in range(5):
            step_plant()
        self.assertIsNotNone(pose.active)
        self.assertTrue(pose.active.streaming)
        stream_pub.publish(Float64MultiArray(data=[0., 0., 0., 0.]))
        for _ in range(100):
            step_plant()
        self.assertTrue(all(abs(degrees(v)) <= 3.0 for v in q))
        stream_pub.publish(Float64MultiArray(data=[float('nan')] * 4))
        for _ in range(5):
            step_plant()
        self.assertIsNone(pose.active)
