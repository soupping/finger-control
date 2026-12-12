"""End-to-end ROS test for the jetson-stamped camera source."""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OFFSET_NS = 224_266_000_000_000  # the Jetson clock is 224266 s behind the host


class DeviceServer:
    """Loopback stand-in for the Jetson TCP server."""

    def __init__(self, handler):
        self._handler = handler
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.listen(4)
        self._socket.settimeout(0.05)
        self.port = self._socket.getsockname()[1]
        self.connections = 0
        self.errors = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                connection, _ = self._socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.connections += 1
            try:
                connection.settimeout(2.0)
                self._handler(connection, self.connections)
            except Exception as error:  # noqa: BLE001 - surface handler failures
                self.errors.append(error)
            finally:
                try:
                    connection.close()
                except OSError:
                    pass

    def close(self):
        self._stop.set()
        try:
            self._socket.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def write_profile(directory):
    path = Path(directory) / "intrinsics.json"
    path.write_text(json.dumps({
        "schema": "finger-camera-intrinsics-1",
        "status": "ready",
        "measured": True,
        "source": "unit test",
        "image_size": [64, 48],
        "K": [50.0, 0.0, 32.0, 0.0, 50.0, 24.0, 0.0, 0.0, 1.0],
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    }))
    return path


class StampedCameraNodeTest(unittest.TestCase):
    def test_capture_stamp_is_shared_by_capture_topic_image_and_info(self):
        import cv2
        import numpy as np
        import rclpy
        from builtin_interfaces.msg import Time as TimeMsg
        from rclpy.node import Node
        from sensor_msgs.msg import CameraInfo, Image

        from finger_vision.camera_node import CameraNode
        from finger_vision.jetson_stamped import HEADER, MAGIC, REQUEST

        payload = cv2.imencode(
            ".jpg", np.full((48, 64, 3), 96, dtype=np.uint8))[1].tobytes()
        stop = threading.Event()

        def handler(connection, index):
            while not stop.is_set():
                if connection.recv(1) != REQUEST:
                    return
                now = time.time_ns()
                j1 = now - OFFSET_NS
                connection.sendall(HEADER.pack(
                    MAGIC, j1, j1 + 1_000, j1 - 30_000_000, len(payload)) + payload)
                time.sleep(0.005)

        server = DeviceServer(handler)
        self.addCleanup(stop.set)
        self.addCleanup(server.close)

        with tempfile.TemporaryDirectory() as directory:
            profile = write_profile(directory)
            rclpy.init(domain_id=193, args=[
                "--ros-args",
                "-p", "source:=jetson-stamped",
                "-p", f"device:=127.0.0.1:{server.port}",
                "-p", f"intrinsics:={profile}",
                "-p", "preprocess:=none",
                "-p", "frame_id:=test_optical",
                "-p", "transport_stats_period_s:=0.0",
                "-p", "response_timeout_s:=1.0",
            ])
            self.addCleanup(rclpy.try_shutdown)
            node = CameraNode()
            self.addCleanup(node.destroy_node)
            self.addCleanup(node.close)
            probe = Node("stamped_camera_probe")
            self.addCleanup(probe.destroy_node)
            images, infos, stamps = [], [], []
            probe.create_subscription(Image, "/finger/camera/image_rect", images.append, 10)
            probe.create_subscription(
                CameraInfo, "/finger/camera/camera_info", infos.append, 10)
            probe.create_subscription(
                TimeMsg, "/finger/camera/capture_stamp", stamps.append, 10)

            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline and not (images and infos and stamps):
                rclpy.spin_once(probe, timeout_sec=0.05)
                rclpy.spin_once(node, timeout_sec=0.001)

            self.assertTrue(images, "no rectified image was published")
            self.assertTrue(infos, "no camera_info was published")
            self.assertTrue(stamps, "no capture_stamp was published")
            self.assertEqual(server.errors, [])

            image_stamps = {(message.header.stamp.sec, message.header.stamp.nanosec)
                            for message in images}
            info_stamps = {(message.header.stamp.sec, message.header.stamp.nanosec)
                           for message in infos}
            capture_stamps = {(message.sec, message.nanosec) for message in stamps}
            common = image_stamps & info_stamps & capture_stamps
            self.assertTrue(common, "image, camera_info, and capture_stamp did not agree")

            latest = max(common)
            image = next(message for message in images
                         if (message.header.stamp.sec,
                             message.header.stamp.nanosec) == latest)
            info = next(message for message in infos
                        if (message.header.stamp.sec,
                            message.header.stamp.nanosec) == latest)
            self.assertEqual(image.header.frame_id, "test_optical")
            self.assertEqual(info.header.frame_id, "test_optical")
            self.assertEqual((image.width, image.height), (64, 48))
            self.assertEqual((info.width, info.height), (64, 48))
            self.assertEqual(image.encoding, "bgr8")

            mapped_ns = latest[0] * 1_000_000_000 + latest[1]
            age_ms = (time.time_ns() - mapped_ns) / 1e6
            # 30 ms capture lead: a receipt stamp would land near zero, and
            # stamp_delay_s is forbidden for this source.
            self.assertGreater(age_ms, 15.0)
            self.assertLess(age_ms, 100.0)

    def test_nonzero_stamp_delay_is_rejected(self):
        import rclpy

        from finger_vision.camera_node import CameraNode

        rclpy.init(domain_id=193, args=[
            "--ros-args",
            "-p", "source:=jetson-stamped",
            "-p", "stamp_delay_s:=0.1",
            "-p", "device:=127.0.0.1:9",
        ])
        self.addCleanup(rclpy.try_shutdown)
        with self.assertRaisesRegex(RuntimeError, "stamp_delay_s"):
            CameraNode()


if __name__ == "__main__":
    unittest.main()
