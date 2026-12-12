#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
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

echo "[start_real] Jetson=${USER_NAME}@${JETSON_IP} -> SSH 127.0.0.1:${PORT}"

cd "$SCRIPT_DIR"
docker compose up -d ros agent
ROS_SSH=(ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros)
"${ROS_SSH[@]}" 'test -r /ws/ros2_ws/install/setup.bash'

scp -q "$REPO_DIR/simulation/scripts/stream_jetson_stamped.py" "${USER_NAME}@${JETSON_IP}:~/stream_jetson_stamped.py"

PIDS=()
cleanup() {
    echo "[start_real] Stopping..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    "${ROS_SSH[@]}" 'pkill -f "[f]inger_bringup|[c]amera_node|[a]priltag_node|[j]oint_controller|[p]ose_controller|[p]ose_planner|[r]obot_state_publisher" || true' 2>/dev/null || true
}
trap cleanup INT TERM EXIT

"${ROS_SSH[@]}" 'pkill -f "[f]inger_bringup|[c]amera_node|[a]priltag_node|[j]oint_controller|[p]ose_controller|[p]ose_planner|[r]obot_state_publisher" || true'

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

"${ROS_SSH[@]}" \
    "export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp && \
     source /ws/ros2_ws/install/setup.bash && \
     ros2 launch finger_bringup control.launch.py bench_motors:=true" \
    >/tmp/finger_control_launch.log 2>&1 &
PIDS+=($!)

echo "[start_real] Running. Logs: /tmp/finger_jetson_stream.log, /tmp/finger_real_launch.log, /tmp/finger_control_launch.log"
echo "[start_real] Press Ctrl+C to stop."
wait -n "${PIDS[@]}"
