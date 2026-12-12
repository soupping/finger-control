#!/usr/bin/env python3
"""Lightweight ROS 2 -> JSONL stdout relay for /finger/imu_chain/state & diagnostics.

Intended to run inside the finger-ros container (or any ROS 2 Jazzy shell) and
feed live IMU chain joint estimates to host GUI applications (e.g. PySide6).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState

NAMES = ("J1", "J2", "J3", "J4")
NS = 1_000_000_000


def _finite_or_none(value: float) -> float | None:
    v = float(value)
    return v if math.isfinite(v) else None


def _emit(payload: dict) -> None:
    try:
        sys.stdout.write(json.dumps(payload, allow_nan=False) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        raise SystemExit(0)


class ImuStateRelay(Node):
    def __init__(self, state_topic: str, diag_topic: str, max_hz: float):
        super().__init__("imu_state_relay")
        self._min_period_ns = int(NS / max_hz) if max_hz > 0 else 0
        self._last_emit_ns = 0
        self.create_subscription(JointState, state_topic, self._on_state, 5)
        if diag_topic:
            self.create_subscription(DiagnosticArray, diag_topic, self._on_diag, 5)
        _emit({
            "type": "relay_ready",
            "state_topic": state_topic,
            "diag_topic": diag_topic,
            "recv_ns": time.time_ns(),
        })

    def _on_state(self, msg: JointState) -> None:
        now = time.time_ns()
        if self._min_period_ns and now - self._last_emit_ns < self._min_period_ns:
            return
        self._last_emit_ns = now
        index = {name: i for i, name in enumerate(msg.name)}
        positions = []
        velocities = []
        valid = []
        for name in NAMES:
            idx = index.get(name)
            pos = _finite_or_none(msg.position[idx]) if idx is not None and idx < len(msg.position) else None
            vel = _finite_or_none(msg.velocity[idx]) if idx is not None and idx < len(msg.velocity) else None
            positions.append(pos)
            velocities.append(vel)
            valid.append(pos is not None)
        stamp_ns = msg.header.stamp.sec * NS + msg.header.stamp.nanosec
        _emit({
            "type": "imu_state",
            "coord": "bench_fwd",
            "stamp_ns": stamp_ns,
            "recv_ns": now,
            "names": list(NAMES),
            "position_rad": positions,
            "velocity_rad_s": velocities,
            "valid": valid,
        })

    def _on_diag(self, msg: DiagnosticArray) -> None:
        joints = {}
        for status in msg.status:
            joint_name = None
            for name in NAMES:
                if f"/{name} " in status.name or status.name.endswith(name):
                    joint_name = name
                    break
            if joint_name is None:
                continue
            kv = {}
            for item in status.values:
                try:
                    val = float(item.value)
                    kv[item.key] = val if math.isfinite(val) else None
                except ValueError:
                    kv[item.key] = item.value
            joints[joint_name] = {
                "level": int(status.level[0]) if isinstance(status.level, (bytes, bytearray)) else int(status.level),
                "message": status.message,
                "values": kv,
            }
        if joints:
            _emit({
                "type": "imu_diag",
                "recv_ns": time.time_ns(),
                "joints": joints,
            })


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-topic", default="/finger/imu_chain/state")
    parser.add_argument("--diag-topic", default="/finger/imu_chain/diagnostics")
    parser.add_argument("--max-hz", type=float, default=50.0)
    parser.add_argument("--exit-on-stdin-eof", action="store_true",
                        help="Terminate immediately when stdin closes (for SSH subprocess lifecycle)")
    args = parser.parse_args(remove_ros_args(args=argv)[1:])

    def _handle_sig(_sig, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    def _watch_stdin():
        try:
            sys.stdin.buffer.read()
        except OSError:
            pass
        os.kill(os.getpid(), signal.SIGTERM)

    if args.exit_on_stdin_eof:
        threading.Thread(target=_watch_stdin, daemon=True).start()

    rclpy.init(args=argv)
    node = ImuStateRelay(args.state_topic, args.diag_topic, args.max_hz)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
