"""Receive the Jetson GStreamer TCP Matroska stream on the workstation (CLI).

Decodes the H.264-in-Matroska stream from ``simulation/scripts/stream_jetson.sh``
over an SSH tunnel using PyAV and saves the last decoded BGR frame as PNG.

Run from ``simulation/``::

    pixi run python -m finger_sim.jetson_camera --frames 60 --save /tmp/jetson-last-frame.png

Exit codes: 0 = ``--frames`` decoded; 2 = connection/stream/decode/write error;
3 = timeout exceeded; 130 = interrupted.
"""

from __future__ import annotations

import argparse
import sys
import time

import av

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8081


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyAV 接收 Jetson TCP Matroska 流：有限帧保存最后一帧 PNG 并打印统计；"
                    "观看预览请用 ffplay，本工具不弹窗")
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help="经 SSH 隧道后的接收地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="默认 8081")
    parser.add_argument("--frames", type=int, default=60,
                        help="取满这么多帧后以退出码 0 结束，默认 60")
    parser.add_argument("--seconds", type=float, default=120.0,
                        help="整次运行的墙钟上限（秒），<=0 不限制；默认 120")
    parser.add_argument("--open-timeout-s", type=float, default=10.0,
                        help="av.open 超时秒数，默认 10")
    parser.add_argument("--io-timeout-s", type=float, default=10.0,
                        help="单次读超时秒数，默认 10")
    parser.add_argument("--save", default=None,
                        help="保存最后一帧 PNG 的路径（BGR 原样写出）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.frames < 1:
        print("jetson_camera: --frames 必须 >= 1", file=sys.stderr)
        return 2

    url = f"tcp://{args.host}:{args.port}"
    started = time.monotonic()
    try:
        # 单次连接，不重试；timeout=(open, read) 为主代理实测可用用法。
        container = av.open(url, format="matroska",
                            timeout=(args.open_timeout_s, args.io_timeout_s))
    except (av.error.FFmpegError, OSError) as exc:
        print(f"jetson_camera: 无法建立流连接: {exc}", file=sys.stderr)
        return 2

    if not container.streams.video:
        container.close()
        print("jetson_camera: 流中没有视频轨", file=sys.stderr)
        return 2
    stream = container.streams.video[0]
    # container 关闭后对象被释放，所有元数据先读好。
    codec = stream.codec_context.name

    decoded = 0
    last_image = None
    last_pts = None
    last_time_s = None
    stop_reason: str | None = None
    error: Exception | None = None
    try:
        for frame in container.decode(stream):
            if args.seconds > 0 and time.monotonic() - started > args.seconds:
                stop_reason = "wall-clock"
                break
            image = frame.to_ndarray(format="bgr24")
            decoded += 1
            last_image = image
            last_pts = frame.pts
            last_time_s = frame.time
            if decoded >= args.frames:
                stop_reason = "frames"
                break
    except (av.error.FFmpegError, OSError) as exc:
        error = exc
    finally:
        container.close()

    elapsed = time.monotonic() - started
    size_note = "无帧"
    if last_image is not None:
        h, w = last_image.shape[:2]
        size_note = f"{w}x{h}"

    saved_note = "未保存"
    if args.save and last_image is not None:
        import cv2

        if not cv2.imwrite(args.save, last_image):
            print(f"jetson_camera: 写 PNG 失败: {args.save}", file=sys.stderr)
            return 2
        saved_note = args.save

    print(f"jetson_camera: codec={codec} frames={decoded}/{args.frames} size={size_note} "
          f"last_pts={last_pts} last_time_s={last_time_s} "
          f"elapsed={elapsed:.2f}s saved={saved_note}"
          + ("" if last_image is None else f" bgr=uint8{last_image.shape}"))

    if error is not None:
        message = str(error)
        print(f"jetson_camera: 流错误（已解码 {decoded} 帧后中断）: {message}", file=sys.stderr)
        if "timed out" in message.lower() or "timeout" in message.lower():
            return 3
        return 2
    if stop_reason == "wall-clock":
        print(f"jetson_camera: 达到 --seconds={args.seconds} 上限，提前停止", file=sys.stderr)
        return 3
    if stop_reason != "frames":
        print(f"jetson_camera: 流 EOS，仅得 {decoded}/{args.frames} 帧，未取满", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("jetson_camera: 被中断", file=sys.stderr)
        sys.exit(130)
