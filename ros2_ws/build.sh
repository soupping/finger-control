#!/usr/bin/env bash
# Build the ROS 2 workspace inside the running container.
set -eo pipefail
cd /ws/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select \
    finger_joints finger_vision finger_napa finger_sim finger_bringup "$@"
echo "built: $(colcon list --names-only | tr '\n' ' ')"
