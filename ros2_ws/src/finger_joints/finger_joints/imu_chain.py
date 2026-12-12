"""Publish synchronized joint-space feedback with no camera or motion commands."""
import argparse
from pathlib import Path
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Imu, JointState

from .inertial import ChainEKF, ClockAligner, Geometry, MAX_GAP, MIN_LEVER, NAMES, NS, Synchronizer


class ImuChain(Node):
    def __init__(self, geometry):
        super().__init__('imu_chain')
        self.clock = ClockAligner()
        self.sync = Synchronizer()
        self.geometry = geometry
        self.filter = ChainEKF(geometry)
        self.pub = self.create_publisher(JointState, '/finger/imu_chain/state', 5)
        self.diag = self.create_publisher(DiagnosticArray, '/finger/imu_chain/diagnostics', 5)
        self.last_diag = 0
        for i in range(4):
            self.create_subscription(Imu, f'/finger/imu/link{i+1}',
                                     lambda m, i=i: self.on_sample(i, m), qos_profile_sensor_data)
        self.create_timer(.02, self.publish_state)
        self.get_logger().info('IMU chain ready; hold still for gravity initialization')

    def on_sample(self, i, msg):
        raw_stamp = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
        now = time.time_ns()
        stamp, stepped = self.clock.align(raw_stamp, now)
        if stamp is None:
            return
        if stepped:
            self.sync = Synchronizer()
            self.filter = ChainEKF(self.geometry)
        if not -50_000_000 <= now - stamp <= MAX_GAP:
            return
        w, a = msg.angular_velocity, msg.linear_acceleration
        sample = np.array([w.x, w.y, w.z, a.x, a.y, a.z])
        pair = self.sync.push(i, stamp, sample)
        if pair is not None:
            n = len(pair[1])
            if n != self.filter.n:
                self.filter = ChainEKF(self.geometry.prefix(n))
            self.filter.step(*pair)

    def publish_state(self):
        f = self.filter
        now = time.time_ns()
        fresh = f.stamp is not None and -50_000_000 <= now - f.stamp <= MAX_GAP
        available = fresh and f.valid
        values = [float('nan')] * 4
        rates = [float('nan')] * 4
        if available:
            values[:f.n] = f.angle.tolist()
            rates[:f.n] = f.rate.tolist()
        state = JointState(name=NAMES, position=values, velocity=rates)
        out_stamp = min(f.stamp, now) if f.stamp is not None else 0
        state.header.stamp.sec, state.header.stamp.nanosec = divmod(out_stamp, NS)
        self.pub.publish(state)
        if now - self.last_diag < NS // 5:
            return
        self.last_diag = now
        diag = DiagnosticArray(header=state.header)
        for i, name in enumerate(NAMES):
            row = DiagnosticStatus(name=f'finger/{name} inertia', hardware_id=f'link{i+1}_imu')
            row.message = f.status if fresh else 'missing synchronized samples'
            if i >= f.n:
                row.level = DiagnosticStatus.STALE
                row.message = f'missing link{f.n+1} or upstream sample'
                diag.status.append(row)
                continue
            if not available:
                row.level = DiagnosticStatus.STALE
            elif f.lever[i] < MIN_LEVER:
                row.level = DiagnosticStatus.WARN
                row.message = 'weak gravity; differential gyro only'
            else:
                row.level = DiagnosticStatus.OK
            values = {'angle_deg': np.degrees(state.position[i]), 'rate_deg_s': np.degrees(rates[i]),
                      'bias_deg_s': np.degrees(f.bias[i]), 'gravity_lever': f.lever[i],
                      'sigma_deg': np.degrees(np.sqrt(f.P[i, i])),
                      'age_ms': (now - f.stamp) / 1e6 if f.stamp else None,
                      'clock_offset_ms': self.clock.offset / 1e6 if self.clock.offset is not None else None}
            row.values = [KeyValue(key=k, value=str(v)) for k, v in values.items() if v is not None]
            diag.status.append(row)
        self.diag.publish(diag)


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('--ref', '--manifest', '--imu-mount'):
        parser.add_argument(arg, type=Path, required=True)
    cfg = parser.parse_args(remove_ros_args(args=args)[1:])
    geometry = Geometry.load(cfg.ref, cfg.manifest, cfg.imu_mount)
    rclpy.init(args=args)
    node = ImuChain(geometry)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
