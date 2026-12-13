#!/usr/bin/env bash
# Record the bench IMU and motor topics into a bag (run inside the container).
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source "${FINGER_WS_SETUP:-/ws/ros2_ws/install/setup.bash}"
set -u
NAME=${1:-run-$(date +%Y%m%d-%H%M%S)}
OUT=/ws/ros2_ws/bags/$NAME
mkdir -p /ws/ros2_ws/bags
echo "recording -> $OUT"
ros2 bag record -o "$OUT" \
    /finger/imu/link1 /finger/imu/link2 /finger/imu/link3 /finger/imu/link4 \
    /finger/imu_chain/state /finger/imu_chain/diagnostics \
    /finger/motors/state /finger/motors/armed /finger/motors/fault
