"""Timestamped JPEG transport for the Jetson camera.

The legacy H.264 sources stamp frames on host receipt, so the capture instant is
unknown to within the link latency.  This transport carries the capture instant
of every JPEG instead.  The device samples its GStreamer pipeline clock when it
receives the request (j1) and again immediately before sending the header (j2),
and reports the buffer's capture time on that same clock (jcap).  The host
records the request time (t0) and the header arrival time (t3) and maps jcap to
the host Unix clock with the NTP midpoint:

    offset  = (t0 + t3) / 2 - (j1 + j2) / 2
    host_ns = jcap + offset

Only exchanges whose network round trip ``(t3 - t0) - (j2 - j1)`` is within
``max_rtt_ns`` are accepted, which bounds the midpoint error to half of that
value (10 ms at the default 20 ms limit); a negative value down to -2 ms is
treated as clock-rate noise rather than a link anomaly.  Frames whose mapped
capture time is future, stale, non-monotonic, or inconsistent with a host clock
step are dropped; there is no fallback to the receipt time.

Wire format, one request/response per frame::

    host   -> device: b"F"
    device -> host  : struct "!4sQQQI"  (magic b"FJ01", j1, j2, jcap, jpeg_size)
                      followed by exactly jpeg_size JPEG bytes
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import socket
import struct
import threading
import time

MAGIC = b"FJ01"
HEADER = struct.Struct("!4sQQQI")
REQUEST = b"F"
MAX_JPEG_BYTES = 4 * 1024 * 1024
MIN_UNIX_NS = 1_500_000_000_000_000_000

DEFAULT_MAX_RTT_NS = 20_000_000          # 20 ms network RTT -> <= 10 ms mapping error
MIN_NETWORK_RTT_NS = -2_000_000          # clock-rate noise, not a clock step
DEFAULT_MAX_FRAME_AGE_NS = 500_000_000   # 0.5 s
DEFAULT_MAX_FUTURE_NS = 10_000_000       # half the RTT bound: mapping uncertainty
DEFAULT_MAX_HOST_CLOCK_STEP_NS = 5_000_000
CAPTURE_AFTER_SEND_NS = 1_000_000        # jcap may lead j2 by this much at most
MAX_OFFSET_STEP_NS = 50_000_000          # a larger per-frame offset jump is a clock step


class ClockMappingError(RuntimeError):
    """A frame's timing cannot be mapped to a trustworthy host capture time."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class FrameTiming:
    """Result of mapping one exchange, all in nanoseconds."""

    host_ns: int          # mapped host Unix capture time
    capture_ns: int       # jcap, on the device pipeline clock
    offset_ns: int        # host clock minus device clock
    network_rtt_ns: int   # (t3 - t0) - (j2 - j1)
    age_ns: int           # t3 - host_ns


def map_capture_stamp(
    *,
    t0_ns: int,
    t0_mono_ns: int,
    t3_ns: int,
    t3_mono_ns: int,
    j1_ns: int,
    j2_ns: int,
    jcap_ns: int,
    max_rtt_ns: int = DEFAULT_MAX_RTT_NS,
    max_frame_age_ns: int = DEFAULT_MAX_FRAME_AGE_NS,
    max_future_ns: int = DEFAULT_MAX_FUTURE_NS,
    max_host_clock_step_ns: int = DEFAULT_MAX_HOST_CLOCK_STEP_NS,
) -> FrameTiming:
    """Map a device capture instant onto the host Unix clock.

    Raises ``ClockMappingError`` with a machine-readable ``reason`` when the
    exchange cannot support a trustworthy stamp.
    """
    if min(t0_ns, t3_ns, j1_ns, j2_ns, jcap_ns) <= 0:
        raise ClockMappingError("invalid_clock")
    if t3_ns <= t0_ns or t3_mono_ns <= t0_mono_ns:
        raise ClockMappingError("invalid_clock")
    if j2_ns < j1_ns:
        raise ClockMappingError("device_order")
    # A request may wait for a fresh frame, so jcap can follow j1; it can never
    # follow the send sample j2.
    if jcap_ns > j2_ns + CAPTURE_AFTER_SEND_NS:
        raise ClockMappingError("capture_after_send")

    unix_span = t3_ns - t0_ns
    mono_span = t3_mono_ns - t0_mono_ns
    if abs(unix_span - mono_span) > max_host_clock_step_ns:
        raise ClockMappingError("host_clock_step")

    network_rtt = unix_span - (j2_ns - j1_ns)
    if network_rtt < MIN_NETWORK_RTT_NS:
        raise ClockMappingError("rtt_negative")
    if network_rtt > max_rtt_ns:
        raise ClockMappingError("rtt_too_large")

    offset = (t0_ns + t3_ns) // 2 - (j1_ns + j2_ns) // 2
    host_ns = jcap_ns + offset
    if host_ns < MIN_UNIX_NS:
        raise ClockMappingError("invalid_clock")

    age = t3_ns - host_ns
    if age < -max_future_ns:
        raise ClockMappingError("future")
    if age > max_frame_age_ns:
        raise ClockMappingError("stale")
    return FrameTiming(
        host_ns=host_ns, capture_ns=jcap_ns, offset_ns=offset,
        network_rtt_ns=network_rtt, age_ns=age)


def decode_jpeg(payload: bytes | bytearray):
    """Decode a JPEG payload to a BGR array (``None`` when the payload is bad)."""
    import cv2
    import numpy as np

    return cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)


def _recv_exact(sock: socket.socket, count: int) -> bytearray:
    buffer = bytearray(count)
    view = memoryview(buffer)
    filled = 0
    while filled < count:
        received = sock.recv_into(view[filled:], count - filled)
        if received == 0:
            raise ConnectionError("jetson-stamped peer closed the connection")
        filled += received
    return buffer


class TransportStats:
    """Thread-safe counters for the receiver's periodic verification log."""

    def __init__(self):
        self._lock = threading.Lock()
        self.connections = 0
        self.total_frames = 0
        self.total_drops = 0
        self.total_reasons = Counter()
        self._frames = 0
        self._drops = 0
        self._reasons = Counter()
        self._rtt_sum = 0
        self._rtt_max = 0
        self._age_sum = 0
        self._age_max = 0
        self._offset_ns = None

    def record_connection(self):
        with self._lock:
            self.connections += 1

    def record_frame(self, timing: FrameTiming, age_ns: int | None = None):
        age_ns = timing.age_ns if age_ns is None else age_ns
        with self._lock:
            self._frames += 1
            self.total_frames += 1
            self._rtt_sum += timing.network_rtt_ns
            self._rtt_max = max(self._rtt_max, timing.network_rtt_ns)
            self._age_sum += age_ns
            self._age_max = max(self._age_max, age_ns)
            self._offset_ns = timing.offset_ns

    def record_drop(self, reason: str):
        with self._lock:
            self._drops += 1
            self.total_drops += 1
            self._reasons[reason] += 1
            self.total_reasons[reason] += 1

    def snapshot(self, reset: bool = True) -> dict:
        with self._lock:
            frames, drops = self._frames, self._drops
            snapshot = {
                "frames": frames,
                "drops": drops,
                "drop_reasons": dict(self._reasons),
                "total_frames": self.total_frames,
                "total_drops": self.total_drops,
                "total_reasons": dict(self.total_reasons),
                "connections": self.connections,
                "rtt_mean_ms": self._rtt_sum / frames / 1e6 if frames else 0.0,
                "rtt_max_ms": self._rtt_max / 1e6 if frames else 0.0,
                "age_mean_ms": self._age_sum / frames / 1e6 if frames else 0.0,
                "age_max_ms": self._age_max / 1e6 if frames else 0.0,
                "offset_s": None if self._offset_ns is None else self._offset_ns / 1e9,
            }
            if reset:
                self._frames = self._drops = 0
                self._reasons = Counter()
                self._rtt_sum = self._rtt_max = 0
                self._age_sum = self._age_max = 0
            return snapshot


class JetsonStampReceiver:
    """Request/response JPEG reader that maps each frame's capture clock.

    ``on_frame(frame, timing)`` runs on the receiver thread with the decoded
    image and its mapped host capture time.  ``decode`` is injectable so the
    wire/clock logic can be tested without OpenCV.
    """

    def __init__(
        self,
        host: str,
        port: int,
        on_frame,
        *,
        max_rtt_ns: int = DEFAULT_MAX_RTT_NS,
        max_frame_age_ns: int = DEFAULT_MAX_FRAME_AGE_NS,
        max_future_ns: int = DEFAULT_MAX_FUTURE_NS,
        connect_timeout_s: float = 2.0,
        response_timeout_s: float = 2.0,
        reconnect_delay_s: float = 0.5,
        decode=None,
        log=None,
    ):
        self.host = str(host)
        self.port = int(port)
        if not 0 < self.port < 65536:
            raise ValueError(f"port out of range: {port!r}")
        self.stats = TransportStats()
        self._on_frame = on_frame
        self._max_rtt_ns = int(max_rtt_ns)
        self._max_frame_age_ns = int(max_frame_age_ns)
        self._max_future_ns = int(max_future_ns)
        self._connect_timeout_s = float(connect_timeout_s)
        self._response_timeout_s = float(response_timeout_s)
        self._reconnect_delay_s = float(reconnect_delay_s)
        self._decode = decode or decode_jpeg
        self._log_sink = log
        self._stop = threading.Event()
        self._socket_lock = threading.Lock()
        self._socket = None
        self._last_stamp_ns = None
        self._thread = threading.Thread(
            target=self._run, name="jetson-stamped-receiver", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._stop.set()
        with self._socket_lock:
            sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _log(self, level: str, text: str):
        if self._log_sink is not None:
            self._log_sink(level, text)

    def _run(self):
        while not self._stop.is_set():
            try:
                sock = socket.create_connection(
                    (self.host, self.port), timeout=self._connect_timeout_s)
            except OSError as error:
                self._log(
                    "warn",
                    f"jetson-stamped connect {self.host}:{self.port} failed: {error}")
                self._stop.wait(self._reconnect_delay_s)
                continue
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(self._response_timeout_s)
                with self._socket_lock:
                    self._socket = sock
                self.stats.record_connection()
                self._log("info", f"jetson-stamped connected to {self.host}:{self.port}")
                self._serve(sock)
            except OSError as error:
                if not self._stop.is_set():
                    self._log("warn", f"jetson-stamped link lost: {error}")
            finally:
                with self._socket_lock:
                    self._socket = None
                try:
                    sock.close()
                except OSError:
                    pass
            if not self._stop.is_set():
                self._stop.wait(self._reconnect_delay_s)

    def _serve(self, sock: socket.socket):
        last_offset_ns = None
        while not self._stop.is_set():
            t0_ns = time.time_ns()
            t0_mono_ns = time.monotonic_ns()
            sock.sendall(REQUEST)
            header = _recv_exact(sock, HEADER.size)
            t3_ns = time.time_ns()
            t3_mono_ns = time.monotonic_ns()
            magic, j1_ns, j2_ns, jcap_ns, size = HEADER.unpack(header)
            if magic != MAGIC:
                self._log("warn", f"jetson-stamped bad magic {magic!r}; reconnecting")
                return
            if not 1 <= size <= MAX_JPEG_BYTES:
                self._log("warn", f"jetson-stamped bad JPEG size {size}; reconnecting")
                return
            try:
                timing = map_capture_stamp(
                    t0_ns=t0_ns, t0_mono_ns=t0_mono_ns, t3_ns=t3_ns,
                    t3_mono_ns=t3_mono_ns, j1_ns=j1_ns, j2_ns=j2_ns, jcap_ns=jcap_ns,
                    max_rtt_ns=self._max_rtt_ns,
                    max_frame_age_ns=self._max_frame_age_ns,
                    max_future_ns=self._max_future_ns)
            except ClockMappingError as error:
                _recv_exact(sock, size)  # keep the request/response stream aligned
                self.stats.record_drop(error.reason)
                self._log("debug", f"jetson-stamped dropped frame: {error.reason}")
                continue
            payload = _recv_exact(sock, size)
            if (last_offset_ns is not None
                    and abs(timing.offset_ns - last_offset_ns) > MAX_OFFSET_STEP_NS):
                self.stats.record_drop("offset_step")
                self._log(
                    "warn",
                    f"jetson-stamped clock offset jumped "
                    f"{(timing.offset_ns - last_offset_ns) / 1e6:+.1f} ms; "
                    "re-baselining the capture clock")
                last_offset_ns = timing.offset_ns
                continue
            if self._last_stamp_ns is not None and timing.host_ns <= self._last_stamp_ns:
                self.stats.record_drop("nonmonotonic")
                self._log("debug", "jetson-stamped dropped non-monotonic frame")
                continue
            frame = self._decode(payload)
            if frame is None:
                self.stats.record_drop("decode")
                self._log("warn", "jetson-stamped dropped undecodable JPEG")
                continue
            # Receiving the JPEG body and decoding can outlast the header
            # exchange. Do not publish a frame which expired in that interval.
            age_ns = time.time_ns() - timing.host_ns
            if not -self._max_future_ns <= age_ns <= self._max_frame_age_ns:
                self.stats.record_drop("stale" if age_ns > 0 else "future")
                continue
            last_offset_ns = timing.offset_ns
            self._last_stamp_ns = timing.host_ns
            self.stats.record_frame(timing, age_ns=age_ns)
            self._on_frame(frame, timing)
