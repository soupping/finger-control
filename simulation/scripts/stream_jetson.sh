#!/usr/bin/env bash
# Jetson CSI / 测试图案 -> H.264(Matroska) -> TCP 推流，全部成熟 GStreamer 元素。
# 两种分辨率均由主代理端到端实测：
#   默认 720p  sensor-mode=4 1280x720@30 4Mbps idrinterval=30，videotestsrc pattern=ball 60 帧验证；
#   --max-resolution sensor-mode=0 3264x2464@21 20Mbps idrinterval=21，42 帧验证，
#   本机实际解码宽高 3264x2464，帧间 PTS 约 20.96 fps——NVMM 硬编码路线 8MP 支持已证实。
# 真实 CSI 相机的最大分辨率链路已实测；默认 720p 相机组合待脚本 smoke，
# 也可先经 gst parse_launch 离线解析确认 caps 可解析。
# 只监听回环 127.0.0.1:8081：跨机访问一律走 SSH 隧道，不对全网开放。
# 前台运行；必须经 ssh -tt 启动，Ctrl+C 才会送达远程 gst-launch（-e 发 EOS，mux 写收尾后退出）。
# 不自动重启、不装依赖、不做任何电机控制。
#
# 用法: stream_jetson.sh [--test-pattern] [--max-resolution|--half-resolution|--control-stream] [--udp-host IP] [--port N]
#   --test-pattern    用 videotestsrc(pattern=ball) 替代 CSI 相机
#   --max-resolution  3264x2464@21，IMX219 sensor-mode=0，20Mbps
#   --half-resolution 同一 sensor-mode=0 的完整视野，经 NVMM 缩放到 1632x1232@21，6Mbps
#   --control-stream  同一 1632x1232 视野，12 fps / 2 Mbps，限制每个客户端积压
#   --udp-host IP     仅用于 --control-stream；在可信 LAN 上单播 RTP/H.264，丢帧不累积旧数据
#   默认              1280x720@30，sensor-mode=4，4Mbps，不缩放
#   --port N         TCP 监听端口，或 RTP 接收端口，默认 8081
#
# 环境变量: JETSON_SENSOR_ID（默认 0）。脚本始终显式指定 sensor-mode：
#           不指定时 argus 会误选 720p@120 的模式 5，见 README 实测记录。
#
# 接收端见 simulation/finger_sim/jetson_camera.py（本机经 SSH 隧道 PyAV 解码）。
set -u

die() {
    printf 'stream_jetson: %s\n' "$1" >&2
    [ $# -ge 2 ] && exit "$2"
    exit 2
}

MODE=camera
PORT=8081
MAX_RES=0
CONTROL=0
UDP_HOST=
while [ $# -gt 0 ]; do
    case $1 in
        --test-pattern) MODE=test ;;
        --max-resolution) MAX_RES=1 ;;
        --half-resolution) MAX_RES=2 ;;
        --control-stream) MAX_RES=2; CONTROL=1 ;;
        --udp-host)
            [ $# -ge 2 ] || die "--udp-host 需要一个 LAN 接收主机地址"
            UDP_HOST=$2
            shift
            ;;
        --port)
            [ $# -ge 2 ] || die "--port 需要一个数字参数"
            PORT=$2
            shift
            ;;
        *) die "未知参数: $1（用法见文件头）" ;;
    esac
    shift
done

command -v gst-launch-1.0 >/dev/null 2>&1 \
    || die "未找到 gst-launch-1.0（Jetson L4T 自带 GStreamer）"
case $PORT in
    '' | *[!0-9]*) die "端口必须是数字: $PORT" ;;
esac
[ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || die "端口超出 1..65535: $PORT"

SENSOR_ID=${JETSON_SENSOR_ID:-0}
if [ "$MAX_RES" != 0 ]; then
    SENSOR_MODE=0
    WIDTH=3264
    HEIGHT=2464
    FPS=21
    BITRATE=20000000
    IDRINTERVAL=21
else
    SENSOR_MODE=4
    WIDTH=1280
    HEIGHT=720
    FPS=30
    BITRATE=4000000
    IDRINTERVAL=30
fi

TCP_OPTIONS=()
if [ "$CONTROL" = 1 ]; then
    [ "$MAX_RES" = 2 ] || die "--control-stream 不能与 --max-resolution 混用"
    FPS=12
    IDRINTERVAL=6
    TCP_OPTIONS=(buffers-soft-max=12 buffers-max=40 recover-policy=keyframe)
fi

OUTPUT_CAPS='video/x-raw(memory:NVMM),format=NV12'
if [ "$MAX_RES" = 2 ]; then
    OUTPUT_CAPS+=',width=1632,height=1232'
    BITRATE=6000000
    [ "$CONTROL" = 0 ] || BITRATE=2000000
    echo "stream_jetson: NVMM 同视野缩放到 1632x1232"
fi

# 管线用 Bash 数组装配：每个元素独立成词，caps 单独引号，
# 绝不做整串字符串拼接（双引号变量展开不会移除转义，会把非法 caps 传给 GST）。
if [ "$MODE" = test ]; then
    SOURCE_CHAIN=(
        videotestsrc is-live=true pattern=ball
        '!'
        "video/x-raw,width=$WIDTH,height=$HEIGHT,framerate=$FPS/1"
    )
    echo "stream_jetson: 测试图案模式 ${WIDTH}x${HEIGHT}@${FPS} ${BITRATE}bps"
else
    SOURCE_CHAIN=(
        nvarguscamerasrc "sensor-id=$SENSOR_ID" "sensor-mode=$SENSOR_MODE"
        '!'
        "video/x-raw(memory:NVMM),format=NV12,width=$WIDTH,height=$HEIGHT,framerate=$FPS/1"
    )
    echo "stream_jetson: 相机模式 sensor-id=$SENSOR_ID sensor-mode=$SENSOR_MODE ${WIDTH}x${HEIGHT}@${FPS} ${BITRATE}bps"
fi

if [ -n "$UDP_HOST" ]; then
    [ "$CONTROL" = 1 ] || die "--udp-host 需要 --control-stream"
    OUTPUT_CHAIN=(mpegtsmux '!'
                  udpsink "host=$UDP_HOST" "port=$PORT" sync=false async=false)
    echo "stream_jetson: MPEG-TS/H.264 UDP 推流到 $UDP_HOST:$PORT"
else
    OUTPUT_CHAIN=(matroskamux streamable=true '!' tcpserversink host=127.0.0.1
                  "port=$PORT" sync=false sync-method=next-keyframe "${TCP_OPTIONS[@]}")
    echo "stream_jetson: 接收端通过 SSH 转发 Jetson 的 127.0.0.1:$PORT"
fi

# exec 让 SIGINT 直达 gst-launch（配合 ssh -tt）；-e 保证停止时发 EOS、Matroska 正常收尾。
exec gst-launch-1.0 -e \
    "${SOURCE_CHAIN[@]}" \
    '!' nvvidconv \
    '!' "$OUTPUT_CAPS" \
    '!' nvv4l2h264enc "bitrate=$BITRATE" "idrinterval=$IDRINTERVAL" insert-sps-pps=true num-B-Frames=0 \
    '!' h264parse \
    '!' "${OUTPUT_CHAIN[@]}"
