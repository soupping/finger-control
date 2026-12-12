#!/usr/bin/env bash
# Start the real bench stack.
#
#   ./start_real.sh            # pure IMU feedback: no camera, no tags, no Jetson
#   ./start_real.sh --vision   # legacy AprilTag/IMU feedback (Jetson camera + real.launch.py)
#
# The feedback mode can also be selected with FINGER_FEEDBACK=imu|vision.
# Set BENCH_MOTORS=false to start read-only; the default enables the operator
# confirmed bench travel exactly as before (control.launch.py itself stays
# read-only until bench_motors:=true or per-axis travel is passed).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
    echo "usage: $0 [--imu|--vision]" >&2
    echo "  --imu     pure IMU chain feedback (default, no camera or Jetson)" >&2
    echo "  --vision  legacy AprilTag/IMU feedback via real.launch.py" >&2
    exit 2
}

MODE="${FINGER_FEEDBACK:-imu}"
for arg in "$@"; do
    case "$arg" in
        --imu) MODE=imu ;;
        --vision) MODE=vision ;;
        -h|--help) usage ;;
        *) echo "[start_real] unknown argument: $arg" >&2; usage ;;
    esac
done
case "$MODE" in
    imu|vision) ;;
    *) echo "[start_real] FINGER_FEEDBACK must be imu or vision, got: $MODE" >&2; usage ;;
esac
BENCH_MOTORS="${BENCH_MOTORS:-true}"

# Only the processes this stack owns are stopped; unrelated ROS sessions survive.
STACK_PATTERN='[c]ontrol.launch.py|[i]mu_chain|[j]oint_controller|[p]ose_controller|[p]ose_planner'
VISION_PATTERN='[r]eal.launch.py|[c]amera_node|[n]apa_detector|[a]priltag_node|[r]obot_state_publisher'
PATTERN="$STACK_PATTERN"
if [ "$MODE" = vision ]; then
    PATTERN="$PATTERN|$VISION_PATTERN"
    PORT="${JETSON_STREAM_PORT:-18082}"
    USER_NAME="${JETSON_USER:-wyyyz}"

    # Auto-detect Jetson IP (prefer wired DHCP lease, fallback to USB gadget 192.168.55.1)
    JETSON_IP="${JETSON_IP:-}"
    if [ -z "$JETSON_IP" ]; then
        LEASE_IP="$(awk '{print $3; exit}' /var/lib/NetworkManager/dnsmasq-enp45s0.leases 2>/dev/null || true)"
        if [ -n "$LEASE_IP" ] && ping -c 1 -W 1 "$LEASE_IP" >/dev/null 2>&1; then
            JETSON_IP="$LEASE_IP"
        else
            JETSON_IP="192.168.55.1"
        fi
    fi
    echo "[start_real] vision feedback: Jetson=${USER_NAME}@${JETSON_IP} -> SSH 127.0.0.1:${PORT}"
else
    echo "[start_real] imu feedback: pure IMU chain, no camera or Jetson"
fi

cd "$SCRIPT_DIR"
docker compose up -d ros agent
ROS_SSH=(ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros)
"${ROS_SSH[@]}" 'test -r /ws/ros2_ws/install/setup.bash'

kill_remote() {
    "${ROS_SSH[@]}" "pkill -f '$PATTERN' || true" 2>/dev/null || true
}

PIDS=()
cleanup() {
    echo "[start_real] Stopping..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    kill_remote
}
trap cleanup INT TERM EXIT

kill_remote

if [ "$MODE" = vision ]; then
    scp -q "$REPO_DIR/simulation/scripts/stream_jetson_stamped.py" \
        "${USER_NAME}@${JETSON_IP}:~/stream_jetson_stamped.py"

    ssh -tt -o ExitOnForwardFailure=yes -L "127.0.0.1:${PORT}:127.0.0.1:8082" \
        "${USER_NAME}@${JETSON_IP}" 'exec python3 -u ~/stream_jetson_stamped.py' \
        >/tmp/finger_jetson_stream.log 2>&1 &
    PIDS+=($!)

    sleep 3

    "${ROS_SSH[@]}" \
        "export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp && \
         source /ws/ros2_ws/install/setup.bash && \
         ros2 launch finger_bringup real.launch.py \
           source:=jetson-stamped device:=127.0.0.1:${PORT} fps:=6.0 \
           detector:=napa napa_min_tag_px:=20 napa_threads:=4 \
           intrinsics:=/ws/ros2_ws/calibration/2026-11-30/camera-jetson-1632x1232.json" \
        >/tmp/finger_real_launch.log 2>&1 &
    PIDS+=($!)

    sleep 2
fi

MOTOR_ARG=""
if [ "$BENCH_MOTORS" = true ]; then
    MOTOR_ARG=" bench_motors:=true"
fi

"${ROS_SSH[@]}" \
    "export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp && \
     source /ws/ros2_ws/install/setup.bash && \
     ros2 launch finger_bringup control.launch.py feedback:=${MODE}${MOTOR_ARG}" \
    >/tmp/finger_control_launch.log 2>&1 &
PIDS+=($!)

if [ "$MODE" = vision ]; then
    echo "[start_real] Running. Logs: /tmp/finger_jetson_stream.log, /tmp/finger_real_launch.log, /tmp/finger_control_launch.log"
else
    echo "[start_real] Running. Logs: /tmp/finger_control_launch.log"
fi
echo "[start_real] Press Ctrl+C to stop."
wait -n "${PIDS[@]}"
