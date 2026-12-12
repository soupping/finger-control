"""Clock mapping and wire tests for the timestamped Jetson JPEG transport."""
from __future__ import annotations

import socket
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finger_vision.jetson_stamped import (  # noqa: E402
    HEADER, MAGIC, MAX_JPEG_BYTES, REQUEST, ClockMappingError, JetsonStampReceiver,
    TransportStats, map_capture_stamp,
)

HOST_NS = 1_790_000_000_000_000_000
OFFSET_NS = 224_266_000_000_000  # the Jetson clock is 224266 s behind the host
MONO_NS = 10_000_000_000
T0 = HOST_NS
T3 = T0 + 4_000_000
J1 = T0 + 2_000_000 - OFFSET_NS
J2 = J1 + 500_000
JCAP = J1 - 30_000_000


def valid_mapping(**overrides):
    arguments = dict(
        t0_ns=T0, t0_mono_ns=MONO_NS, t3_ns=T3, t3_mono_ns=MONO_NS + (T3 - T0),
        j1_ns=J1, j2_ns=J2, jcap_ns=JCAP)
    arguments.update(overrides)
    return arguments


class CaptureClockMappingTest(unittest.TestCase):
    def test_maps_capture_instant_through_a_large_clock_offset(self):
        timing = map_capture_stamp(**valid_mapping())
        self.assertEqual(timing.host_ns, T0 - 28_250_000)
        self.assertEqual(timing.offset_ns, OFFSET_NS - 250_000)
        self.assertEqual(timing.network_rtt_ns, 3_500_000)
        self.assertEqual(timing.age_ns, 32_250_000)

    def test_mapping_tracks_device_clock_drift_across_frames(self):
        rate = 1e-4  # 100 ppm device clock drift
        start = HOST_NS
        for frame in range(1000):
            capture = start + frame * 125_000_000
            request = capture + 20_000_000
            t3 = request + 5_000_000  # 2 ms each way, 1 ms of device work
            device = lambda host_ns: int(host_ns - OFFSET_NS
                                         + rate * (host_ns - start))
            timing = map_capture_stamp(
                t0_ns=request, t0_mono_ns=MONO_NS + (request - start),
                t3_ns=t3, t3_mono_ns=MONO_NS + (t3 - start),
                j1_ns=device(request + 2_000_000),      # request arrival
                j2_ns=device(request + 3_000_000),      # 1 ms of device work
                jcap_ns=device(capture))
            self.assertLess(abs(timing.host_ns - capture), 100_000,
                            f"frame {frame}: drift leaked into the capture stamp")
            self.assertGreaterEqual(timing.network_rtt_ns, 0)
            self.assertLessEqual(timing.network_rtt_ns, 20_000_000)

    def test_rejects_untrustworthy_exchanges(self):
        cases = [
            ("invalid_clock", dict(t0_ns=0)),
            ("device_order", dict(j2_ns=J1 - 1)),
            ("capture_after_send", dict(jcap_ns=J2 + 2_000_000)),
            ("host_clock_step", dict(t3_mono_ns=MONO_NS + (T3 - T0) + 10_000_000)),
            ("rtt_too_large", dict(t3_ns=T0 + 40_000_000,
                                   t3_mono_ns=MONO_NS + 40_000_000)),
            ("rtt_negative", dict(t3_ns=T0 + 100_000, t3_mono_ns=MONO_NS + 100_000,
                                  j2_ns=J1 + 3_000_000)),
            ("stale", dict(jcap_ns=J1 - 1_000_000_000)),
            ("future", dict(t3_ns=T0 + 100_000, t3_mono_ns=MONO_NS + 100_000,
                            j2_ns=J1 + 10_000, jcap_ns=J1 + 900_000,
                            max_future_ns=0)),
            ("invalid_clock", dict(j1_ns=10**18, j2_ns=10**18 + 1, jcap_ns=1)),
        ]
        for reason, overrides in cases:
            with self.subTest(reason=reason):
                with self.assertRaises(ClockMappingError) as raised:
                    map_capture_stamp(**valid_mapping(**overrides))
                self.assertEqual(raised.exception.reason, reason)


class TransportStatsTest(unittest.TestCase):
    def test_drop_only_interval_reports_no_offset(self):
        stats = TransportStats()
        stats.record_drop("stale")
        snapshot = stats.snapshot()
        self.assertEqual(snapshot["drops"], 1)
        self.assertIsNone(snapshot["offset_s"])
        self.assertEqual(snapshot["total_reasons"], {"stale": 1})
        self.assertEqual(stats.snapshot()["drops"], 0)


class DeviceServer:
    """Loopback stand-in for the Jetson TCP server; one handler call per client."""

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
            except Exception as error:  # noqa: BLE001 - report handler failures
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


def read_request(connection):
    if connection.recv(1) != REQUEST:
        raise AssertionError("device received something other than the b'F' request")


def send_frame(connection, payload, *, offset_ns=OFFSET_NS, jcap_ns=None,
               device_span_ns=1_000, capture_lead_ns=30_000_000, fragments=None,
               fragment_delay_s=0.0, magic=MAGIC, size=None):
    now = time.time_ns()
    j1 = now - offset_ns
    if jcap_ns is None:
        jcap_ns = j1 - capture_lead_ns
    j2 = j1 + device_span_ns
    data = HEADER.pack(magic, j1, j2, jcap_ns,
                       len(payload) if size is None else size) + payload
    if fragments is None:
        connection.sendall(data)
        return
    for start in range(0, len(data), fragments):
        connection.sendall(data[start:start + fragments])
        if fragment_delay_s:
            time.sleep(fragment_delay_s)


class ReceiverWireTest(unittest.TestCase):
    def receiver(self, port, callback, **kwargs):
        receiver = JetsonStampReceiver(
            "127.0.0.1", port, callback, decode=lambda payload: payload,
            reconnect_delay_s=0.01, response_timeout_s=0.5, **kwargs)
        receiver.start()
        self.addCleanup(receiver.close)
        return receiver

    def test_fragmented_header_and_payload_are_reassembled(self):
        payload = bytes(range(64))
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            send_frame(connection, payload, fragments=6, fragment_delay_s=0.001)
            read_request(connection)

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append((frame, timing)),
                                               received.set()))

        self.assertTrue(received.wait(2.0))
        self.assertEqual(server.errors, [])
        frame, timing = frames[0]
        self.assertEqual(frame, payload)
        # A fragmented header stretches the exchange, so the midpoint error is
        # bounded by half the network RTT (the transport's 10 ms contract).
        self.assertLessEqual(abs((timing.host_ns - timing.capture_ns) - OFFSET_NS),
                             10_000_000)
        self.assertGreaterEqual(timing.network_rtt_ns, 0)
        self.assertLessEqual(timing.network_rtt_ns, 20_000_000)

        stats = receiver.stats.snapshot()
        self.assertEqual(stats["frames"], 1)
        self.assertEqual(stats["total_frames"], 1)
        self.assertGreaterEqual(stats["rtt_mean_ms"], 0.0)
        self.assertLessEqual(stats["rtt_max_ms"], 20.0)
        self.assertGreater(stats["age_mean_ms"], 20.0)
        self.assertLess(stats["age_mean_ms"], 80.0)
        self.assertAlmostEqual(stats["offset_s"], OFFSET_NS / 1e9, delta=0.01)

    def test_frame_captured_while_waiting_for_the_request_is_mapped(self):
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            now = time.time_ns()
            j1 = now - OFFSET_NS
            time.sleep(0.02)
            jcap = j1 + 15_000_000  # a fresh frame arrived during the wait
            j2 = j1 + 20_000_000
            connection.sendall(HEADER.pack(MAGIC, j1, j2, jcap, 5) + b"fresh")
            read_request(connection)

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append((frame, timing)),
                                               received.set()))

        self.assertTrue(received.wait(2.0))
        frame, timing = frames[0]
        self.assertEqual(frame, b"fresh")
        self.assertLessEqual(abs((timing.host_ns - timing.capture_ns) - OFFSET_NS),
                             10_000_000)
        self.assertLess(timing.age_ns, 20_000_000)
        self.assertEqual(receiver.stats.snapshot(reset=False)["total_drops"], 0)

    def test_invalid_frame_is_dropped_and_the_stream_stays_aligned(self):
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            send_frame(connection, b"stale", jcap_ns=time.time_ns() - OFFSET_NS
                       - 2_000_000_000)
            read_request(connection)
            send_frame(connection, b"good")
            while connection.recv(1):
                pass

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append(frame), received.set()))

        self.assertTrue(received.wait(2.0))
        self.assertEqual(frames, [b"good"])
        stats = receiver.stats.snapshot(reset=False)
        self.assertEqual(stats["total_frames"], 1)
        self.assertEqual(stats["total_reasons"], {"stale": 1})

    def wait_until(self, predicate, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_body_delayed_beyond_capture_window_is_not_published(self):
        frames = []
        def handler(connection, index):
            read_request(connection)
            stamp = time.time_ns() - OFFSET_NS
            connection.sendall(HEADER.pack(MAGIC, stamp, stamp, stamp, 1))
            time.sleep(.10)
            connection.sendall(b'x')
            while connection.recv(1):
                pass

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(server.port, lambda frame, timing: frames.append(frame),
                                 max_frame_age_ns=60_000_000)
        self.assertTrue(self.wait_until(
            lambda: receiver.stats.snapshot(reset=False)["total_reasons"] == {"stale": 1}))
        self.assertEqual(frames, [])

    def test_nonmonotonic_capture_time_is_dropped(self):
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            send_frame(connection, b"first")
            read_request(connection)
            send_frame(connection, b"second", jcap_ns=time.time_ns() - OFFSET_NS
                       - 200_000_000)
            while connection.recv(1):
                pass

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append(frame), received.set()))

        self.assertTrue(received.wait(2.0))
        self.assertTrue(self.wait_until(
            lambda: receiver.stats.snapshot(reset=False)["total_reasons"]
            == {"nonmonotonic": 1}))
        self.assertEqual(frames, [b"first"])

    def test_device_clock_step_drops_one_frame_then_rebaselines(self):
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            send_frame(connection, b"before")
            read_request(connection)
            send_frame(connection, b"step", offset_ns=OFFSET_NS + 200_000_000)
            read_request(connection)
            send_frame(connection, b"after", offset_ns=OFFSET_NS + 200_000_000)
            while connection.recv(1):
                pass

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append(frame),
                                               len(frames) >= 2 and received.set()))

        self.assertTrue(received.wait(2.0))
        self.assertEqual(frames, [b"before", b"after"])
        self.assertEqual(receiver.stats.snapshot(reset=False)["total_reasons"],
                         {"offset_step": 1})

    def test_reconnects_after_the_device_closes(self):
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            send_frame(connection, bytes([index]) * 8)

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append(frame),
                                               len(frames) >= 2 and received.set()))

        self.assertTrue(received.wait(3.0))
        self.assertGreaterEqual(server.connections, 2)
        self.assertGreaterEqual(receiver.stats.snapshot()["connections"], 2)
        self.assertNotEqual(frames[0], frames[1])

    def test_protocol_error_reconnects(self):
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            if index == 1:
                connection.sendall(HEADER.pack(b"XXXX", 1, 2, 3, 4) + b"junk")
                return
            send_frame(connection, b"after-error")

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append(frame), received.set()))

        self.assertTrue(received.wait(3.0))
        self.assertEqual(frames, [b"after-error"])
        self.assertGreaterEqual(server.connections, 2)

    def test_oversized_jpeg_header_reconnects_without_reading_payload(self):
        frames = []
        received = threading.Event()

        def handler(connection, index):
            read_request(connection)
            if index == 1:
                connection.sendall(HEADER.pack(MAGIC, 1, 2, 3, MAX_JPEG_BYTES + 1))
                return
            send_frame(connection, b"after-oversize")

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = self.receiver(
            server.port, lambda frame, timing: (frames.append(frame), received.set()))

        self.assertTrue(received.wait(3.0))
        self.assertEqual(frames, [b"after-oversize"])
        self.assertGreaterEqual(server.connections, 2)

    def test_close_stops_the_thread_even_while_waiting_for_a_frame(self):
        connections = threading.Event()

        def handler(connection, index):
            connections.set()
            while connection.recv(1):
                pass

        server = DeviceServer(handler)
        self.addCleanup(server.close)
        receiver = JetsonStampReceiver(
            "127.0.0.1", server.port, lambda frame, timing: None,
            decode=lambda payload: payload, response_timeout_s=10.0)
        receiver.start()
        self.assertTrue(connections.wait(2.0))

        started = time.monotonic()
        receiver.close()
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertFalse(receiver.alive)


if __name__ == "__main__":
    unittest.main()
