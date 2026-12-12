#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson CSI 相机 -> JPEG -> TCP，每帧携带相机管线时钟戳（时间同步用）。

与 stream_jetson.sh --control-stream 使用同一路相机与视野：
nvarguscamerasrc sensor-id=0 sensor-mode=0 (3264x2464@12) -> nvvidconv
1632x1232 NVMM I420 -> nvjpegenc quality=90 -> appsink(max-buffers=1 drop=true)。
区别是本脚本不推 H.264，而是按请求回一帧带时间戳的 JPEG，供接收端把
Jetson 的采集时刻映射到本机 Unix 时间。

协议（接收端主动，单客户端，顺序请求）：
  接收端发送 1 字节 b'F'；
  发送端记录 j1 = 管线时钟当前时间（Gst 管线时钟，即 CLOCK_MONOTONIC ns）；
  从 appsink 取最新 JPEG 样本，用 GstBuffer PTS 经 GstSegment 换算为 running
  time，再加管线 base_time 得到采集时刻 jcap（nvjpegenc 保留 PTS，不臆造曝光时间）；
  发送前记录 j2 = 同一时钟当前时间；
  对这三个时间使用同一次 NTP 系统时间与管线时钟的差值，换算为 Unix ns；
  发送 struct '!4sQQQI' 头：b'FJ01', j1, j2, jcap, jpeg 字节数（1..4194304），
  随后紧跟 JPEG 数据。接收端在收到头后立刻记录 t3，用 (t0+t3)/2 与
  (j1+j2)/2 的中点差把 jcap 映射到本机时间；本脚本不做任何回退。

只监听回环 127.0.0.1（跨机访问一律走 SSH 隧道），一次只服务一个客户端，
客户端断开后继续监听等待重连。时间戳无效（PTS/segment/base_time 缺失、采集
时刻晚于当前时钟）的帧直接丢弃并断开本次连接，绝不改用接收时刻冒充采集时刻。

用法: stream_jetson_stamped.py [--port N]   （默认端口 8082）
就绪时在 stdout 打印 listening 并 flush；前台运行，Ctrl+C / SIGTERM 干净退出。
"""

import argparse
import signal
import socket
import struct
import sys
import time

import gi

gi.require_version('Gst', '1.0')
from gi.repository import Gst  # noqa: E402

DEFAULT_PORT = 8082
MAX_JPEG_BYTES = 4194304
MAGIC = b'FJ01'
HEADER = struct.Struct('!4sQQQI')
PULL_TIMEOUT_NS = 200 * 1000 * 1000  # 单次取帧最多等 200 ms
PULL_ATTEMPTS = 5
SOCKET_POLL_S = 0.5
SEND_TIMEOUT_S = 5.0

PIPELINE_DESC = (
    'nvarguscamerasrc sensor-id=0 sensor-mode=0 ! '
    'video/x-raw(memory:NVMM),format=NV12,width=3264,height=2464,framerate=12/1 ! '
    'nvvidconv ! '
    'video/x-raw(memory:NVMM),format=I420,width=1632,height=1232 ! '
    'nvjpegenc quality=90 ! '
    'appsink name=sink max-buffers=1 drop=true sync=false'
)

STOP = False


def _on_signal(signum, frame):
    global STOP
    STOP = True


def die(message):
    print('stream_jetson_stamped: %s' % message, file=sys.stderr, flush=True)
    sys.exit(1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Jetson 相机 JPEG 时间戳推流服务：单客户端、按 b\'F\' 请求回帧')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT,
                        help='TCP 监听端口（仅回环），默认 %d' % DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error('--port 超出 1..65535: %d' % args.port)
    return args


def poll_bus(bus):
    """非阻塞排空 bus；返回 False 表示管线已出错或 EOS，需要退出。"""
    while True:
        message = bus.pop()
        if message is None:
            return True
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            print('stream_jetson_stamped: 管线错误: %s (%s)' % (error.message, debug),
                  file=sys.stderr, flush=True)
            return False
        if message.type == Gst.MessageType.EOS:
            print('stream_jetson_stamped: 管线 EOS，相机流已结束',
                  file=sys.stderr, flush=True)
            return False
        if message.type == Gst.MessageType.WARNING:
            warning, debug = message.parse_warning()
            print('stream_jetson_stamped: 管线警告: %s (%s)' % (warning.message, debug),
                  file=sys.stderr, flush=True)


def capture_time(sample, base_time):
    """由样本 PTS/segment/base_time 求采集时刻（管线时钟 ns）；无效返回 None。"""
    buffer = sample.get_buffer()
    if buffer is None:
        return None
    pts = buffer.pts
    if pts == Gst.CLOCK_TIME_NONE:
        return None
    segment = sample.get_segment()
    if segment is None or segment.format != Gst.Format.TIME:
        return None
    running = segment.to_running_time(Gst.Format.TIME, pts)
    if running == Gst.CLOCK_TIME_NONE:
        return None
    if base_time == Gst.CLOCK_TIME_NONE or base_time <= 0:
        return None
    return base_time + running


def pull_frame(sink, base_time, clock):
    """取一帧时间戳有效的 JPEG 样本；返回 (sample, jcap) 或 (None, None)。"""
    for _ in range(PULL_ATTEMPTS):
        # JetPack 4 may provide gst-plugins-base without GstApp introspection.
        sample = sink.emit('try-pull-sample', PULL_TIMEOUT_NS)
        if sample is None:
            return None, None
        jcap = capture_time(sample, base_time)
        if jcap is None:
            continue
        # 采集不可能发生在当前时钟之后；否则 PTS 语义不可信，丢弃该帧。
        if jcap > clock.get_time():
            continue
        return sample, jcap
    return None, None


def serve_client(conn, sink, pipeline, bus, clock):
    """服务一个客户端直到其断开；返回 True 继续监听，False 表示管线故障。"""
    try:
        while not STOP:
            if not poll_bus(bus):
                return False
            try:
                request = conn.recv(1)
            except socket.timeout:
                continue
            except OSError as exc:
                print('stream_jetson_stamped: 客户端读失败: %s' % exc,
                      file=sys.stderr, flush=True)
                return True
            if not request:
                return True
            if request != b'F':
                print('stream_jetson_stamped: 协议错误，收到 %r 而非 b\'F\''
                      % request, file=sys.stderr, flush=True)
                return True

            j1 = clock.get_time()
            base_time = pipeline.get_base_time()
            sample, jcap = pull_frame(sink, base_time, clock)
            if sample is None:
                print('stream_jetson_stamped: 未取到时间戳有效的帧（相机未出帧或 PTS 无效）',
                      file=sys.stderr, flush=True)
                return True

            buffer = sample.get_buffer()
            size = buffer.get_size()
            if not 1 <= size <= MAX_JPEG_BYTES:
                print('stream_jetson_stamped: JPEG 大小越界: %d' % size,
                      file=sys.stderr, flush=True)
                return True
            data = buffer.extract_dup(0, size)
            if len(data) != size or data[:2] != b'\xff\xd8':
                print('stream_jetson_stamped: 样本不是有效 JPEG（%d 字节）' % size,
                      file=sys.stderr, flush=True)
                return True

            # One offset for the entire exchange: even a timesyncd step
            # cannot distort the relative times within this frame.
            before = clock.get_time()
            utc = int(time.time() * Gst.SECOND)  # JetPack Python 3.6
            j2 = clock.get_time()
            offset = utc - (before + j2) // 2
            if j2 < j1 or jcap > j2:
                print('stream_jetson_stamped: 时钟顺序非法 j1=%d j2=%d jcap=%d'
                      % (j1, j2, jcap), file=sys.stderr, flush=True)
                return True

            header = HEADER.pack(MAGIC, j1 + offset, j2 + offset, jcap + offset, size)
            try:
                # 发送用较宽的超时（隧道吞吐），读请求仍保持短超时以便轮询 bus/信号。
                conn.settimeout(SEND_TIMEOUT_S)
                conn.sendall(header)
                conn.sendall(data)
            except OSError as exc:
                print('stream_jetson_stamped: 客户端写失败: %s' % exc,
                      file=sys.stderr, flush=True)
                return True
            finally:
                conn.settimeout(SOCKET_POLL_S)
    finally:
        conn.close()
    return True


def main(argv=None):
    args = parse_args(argv)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    Gst.init(None)
    try:
        pipeline = Gst.parse_launch(PIPELINE_DESC)
    except Exception as exc:  # GLib.Error / 元素缺失
        die('构建管线失败（检查 nvarguscamerasrc/nvjpegenc）: %s' % exc)
    sink = pipeline.get_by_name('sink')
    if sink is None:
        die('管线中缺少 appsink')

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(('127.0.0.1', args.port))
        listener.listen(1)
    except OSError as exc:
        listener.close()
        pipeline.set_state(Gst.State.NULL)
        die('无法监听 127.0.0.1:%d: %s' % (args.port, exc))
    listener.settimeout(SOCKET_POLL_S)

    if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        listener.close()
        pipeline.set_state(Gst.State.NULL)
        die('管线无法进入 PLAYING（相机被占用或参数不被支持）')
    state_return, state, _ = pipeline.get_state(10 * Gst.SECOND)
    if state_return == Gst.StateChangeReturn.FAILURE or state != Gst.State.PLAYING:
        listener.close()
        pipeline.set_state(Gst.State.NULL)
        die('管线启动失败: ret=%s state=%s' % (state_return, state))

    bus = pipeline.get_bus()
    clock = pipeline.get_clock()
    if clock is None:
        listener.close()
        pipeline.set_state(Gst.State.NULL)
        die('管线没有可用时钟')

    print('stream_jetson_stamped: 127.0.0.1:%d，等待客户端（SSH 隧道转发）' % args.port,
          flush=True)
    print('listening', flush=True)

    exit_code = 0
    try:
        while not STOP:
            if not poll_bus(bus):
                exit_code = 1
                break
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError as exc:
                print('stream_jetson_stamped: accept 失败: %s' % exc,
                      file=sys.stderr, flush=True)
                exit_code = 1
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(SOCKET_POLL_S)
            print('stream_jetson_stamped: 客户端已连接', flush=True)
            try:
                if not serve_client(conn, sink, pipeline, bus, clock):
                    exit_code = 1
                    break
            finally:
                conn.close()
            print('stream_jetson_stamped: 客户端已断开，继续监听', flush=True)
    finally:
        listener.close()
        pipeline.set_state(Gst.State.NULL)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
