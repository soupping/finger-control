# finger_napa

C++ ROS 2 node for the NAPA AprilTag detector. It subscribes to
`/finger/camera/image_rect` (mono8, or bgr8/bgra8) and publishes
`apriltag_msgs/AprilTagDetectionArray` on `/finger/tags`, preserving the image
header. The default configuration is `min_tag_px=20`, `threads=4`,
`max_hamming=0`, which detects all five bench tags at 1632x1232.

NAPA reports OpenCV-order corners in pixel-centre coordinates. The node
converts them to upstream AprilTag order (counter-clockwise, pixel-corner
coordinates) so existing calibration and joint-estimation code is unchanged:
`[1, 0, 3, 2]` and `+0.5 px`.

The vendored core is NAPA commit `83712d591a5ba88e4e7817a352c50261c05b0711`
from <https://github.com/zwatx/NAPA>, under GPL-3.0-only. See
`third_party/napa/LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES`. Redistributing
a build that includes it requires GPLv3 compliance.

Build and run:

```bash
cd ros2_ws
ssh finger-ros '/ws/ros2_ws/build.sh --packages-select finger_napa'
ssh finger-ros 'source /ws/ros2_ws/install/setup.bash && \
  ros2 run finger_napa napa_detector_node --ros-args \
  -p image_topic:=/finger/camera/image_rect \
  -p detections_topic:=/finger/tags'
```

Use `detector:=napa` in `real.launch.py`; `detector:=apriltag` keeps the old
`apriltag_ros` backend.
