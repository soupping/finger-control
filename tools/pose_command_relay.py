#!/usr/bin/env python3
"""Lightweight stdin JSONL -> ROS 2 command bridge for /finger/pose/{target,stream,stop}.

Runs inside the finger-ros container (or a local ROS 2 Jazzy shell) over SSH stdin/stdout
to let the host GUI issue single-shot pose targets, continuous streaming poses, releases,
and operator stops without spawning a subprocess per command.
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
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Bool, Float64MultiArray, String


def _emit(payload: dict) -> None:
    try:
        sys.stdout.write(json.dumps(payload, allow_nan=False) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        raise SystemExit(0)


def _valid_deg4(values) -> list[float] | None:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return None
    out: list[float] = []
    for value in values:
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fval):
            return None
        out.append(fval)
    return out


class PoseCommandRelay(Node):
    """Bridge JSONL stdin commands to /finger/pose/target, /stream, and /stop."""

    def __init__(
        self,
        target_topic: str,
        stream_topic: str,
        stop_topic: str,
        status_topic: str,
        result_topic: str,
    ):
        super().__init__("pose_command_relay")
        self._target_pub = self.create_publisher(Float64MultiArray, target_topic, 10)
        self._stream_pub = self.create_publisher(Float64MultiArray, stream_topic, 10)
        self._stop_pub = self.create_publisher(Bool, stop_topic, 10)
        arm_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._arm_pub = self.create_publisher(Bool, "/finger/arm", arm_qos)
        self.create_subscription(String, status_topic, self._on_status, 10)
        result_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(String, result_topic, self._on_result, result_qos)
        self._armed: bool | None = None
        self._fault: bool | None = None
        self.create_subscription(
            Bool, "/finger/motors/armed", self._on_armed, qos_profile_sensor_data
        )
        self.create_subscription(
            Bool, "/finger/motors/fault", self._on_fault, qos_profile_sensor_data
        )
        _emit({
            "type": "cmd_ready",
            "target_topic": target_topic,
            "stream_topic": stream_topic,
            "recv_ns": time.time_ns(),
        })

    def _on_status(self, msg: String) -> None:
        _emit({"type": "pose_status", "raw": msg.data, "recv_ns": time.time_ns()})

    def _on_result(self, msg: String) -> None:
        _emit({"type": "pose_result", "raw": msg.data, "recv_ns": time.time_ns()})

    def _on_armed(self, msg: Bool) -> None:
        val = bool(msg.data)
        if val != self._armed:
            self._armed = val
            _emit({"type": "motor_flags", "armed": self._armed, "fault": self._fault})

    def _on_fault(self, msg: Bool) -> None:
        val = bool(msg.data)
        if val != self._fault:
            self._fault = val
            _emit({"type": "motor_flags", "armed": self._armed, "fault": self._fault})

    def handle_command(self, obj: dict) -> None:
        cmd = str(obj.get("cmd", "")).strip()
        if cmd == "target":
            deg = _valid_deg4(obj.get("deg"))
            if deg is None:
                _emit({"type": "cmd_err", "error": "target requires 4 finite degrees"})
                return
            self._target_pub.publish(Float64MultiArray(data=deg))
            _emit({"type": "cmd_ack", "cmd": "target", "deg": deg})
        elif cmd == "stream":
            deg = _valid_deg4(obj.get("deg"))
            if deg is None:
                _emit({"type": "cmd_err", "error": "stream requires 4 finite degrees"})
                return
            self._stream_pub.publish(Float64MultiArray(data=deg))
            _emit({"type": "cmd_ack", "cmd": "stream", "deg": deg})
        elif cmd == "release":
            self._stream_pub.publish(Float64MultiArray(data=[math.nan] * 4))
            _emit({"type": "cmd_ack", "cmd": "release"})
        elif cmd == "arm":
            enabled = bool(obj.get("enabled", True))
            self._arm_pub.publish(Bool(data=enabled))
            _emit({"type": "cmd_ack", "cmd": "arm", "enabled": enabled})
        elif cmd == "stop":
            self._stream_pub.publish(Float64MultiArray(data=[math.nan] * 4))
            self._stop_pub.publish(Bool(data=True))
            _emit({"type": "cmd_ack", "cmd": "stop"})
        else:
            _emit({"type": "cmd_err", "error": f"unknown cmd: {cmd!r}"})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-topic", default="/finger/pose/target")
    parser.add_argument("--stream-topic", default="/finger/pose/stream")
    parser.add_argument("--stop-topic", default="/finger/pose/stop")
    parser.add_argument("--status-topic", default="/finger/pose/status")
    parser.add_argument("--result-topic", default="/finger/pose/result")
    parser.add_argument("--exit-on-stdin-eof", action="store_true")
    args = parser.parse_args(remove_ros_args(args=argv)[1:])

    stop_evt = threading.Event()

    def _handle_sig(_sig, _frame):
        stop_evt.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _handle_sig)

    rclpy.init(args=argv)
    node = PoseCommandRelay(
        args.target_topic,
        args.stream_topic,
        args.stop_topic,
        args.status_topic,
        args.result_topic,
    )

    def _read_stdin():
        try:
            for line in iter(sys.stdin.readline, ""):
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError as exc:
                    _emit({"type": "cmd_err", "error": f"bad json: {exc}"})
                    continue
                if isinstance(obj, dict):
                    node.handle_command(obj)
        except OSError:
            pass
        if args.exit_on_stdin_eof:
            try:
                node.handle_command({"cmd": "release"})
            except Exception:  # noqa: BLE001
                pass
            stop_evt.set()

    threading.Thread(target=_read_stdin, daemon=True).start()

    try:
        while rclpy.ok() and not stop_evt.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        stop_evt.set()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
