#!/usr/bin/env bash
# Start the real bench pure-IMU control stack.
#
#   ./start_real.sh                  # enable operator-confirmed bench travel + 4-axis PID
#   BENCH_MOTORS=false ./start_real.sh   # read-only IMU chain estimation
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "usage: $0 [--read-only]" >&2
    exit 2
}

BENCH_MOTORS="${BENCH_MOTORS:-true}"
CONTROL_MODE="${CONTROL_MODE:-pid}"
for arg in "$@"; do
    case "$arg" in
        --read-only) BENCH_MOTORS=false ;;
        -h|--help) usage ;;
        *) echo "[start_real] unknown argument: $arg" >&2; usage ;;
    esac
done

STACK_PATTERN='[c]ontrol.launch.py|[i]mu_chain|[j]oint_controller|[p]ose_controller|[p]ose_planner'

cd "$SCRIPT_DIR"
docker compose up -d ros agent
ROS_SSH=(ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros)
"${ROS_SSH[@]}" 'test -r /ws/ros2_ws/install/setup.bash'

kill_remote() {
    "${ROS_SSH[@]}" "pkill -f '$STACK_PATTERN' || true" 2>/dev/null || true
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

MOTOR_ARG=""
if [ "$BENCH_MOTORS" = true ]; then
    MOTOR_ARG=" bench_motors:=true"
fi

"${ROS_SSH[@]}" \
    "export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp && \
     source /ws/ros2_ws/install/setup.bash && \
     ros2 launch finger_bringup control.launch.py control_mode:=${CONTROL_MODE}${MOTOR_ARG}" \
    >/tmp/finger_control_launch.log 2>&1 &
PIDS+=($!)

echo "[start_real] pure-IMU (${CONTROL_MODE}, bench_motors=${BENCH_MOTORS}). Log: /tmp/finger_control_launch.log"
echo "[start_real] Press Ctrl+C to stop."
wait -n "${PIDS[@]}"
