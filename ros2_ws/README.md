# ROS 2 workspace (finger-control)

ROS 2 Jazzy host stack for the four-joint finger, running inside the `finger-ros` Docker container.

- `sim.launch.py`: MuJoCo simulation + AprilTag + CAD estimator + display.
- `real.launch.py`: Real camera + NAPA/`apriltag_ros` detector + optional CAD display (`estimator:=true`).
- `control.launch.py`: Supervised real-hardware control plane (see [BRINGUP.md](BRINGUP.md) and [SPEC.md](SPEC.md)).

## Pipeline

```
MuJoCo hardware_sim (sim)                   ESP32-S3 micro-ROS + camera (real)
  /finger/camera/image_rect  ──┐              /finger/camera/image_rect
  /finger/camera/camera_info ──┤ same snapshot│  /finger/camera/camera_info
  /finger/imu/link1..4 ────────┤ Unix stamp   │  /finger/imu/link1..4
                               ▼              ▼
                         apriltag_ros (36h11)
                               │ /finger/tags
                               ▼
                    finger_joints joint_estimator
                    full-chain CAD reprojection + differential-gyro fusion
                               │ /finger/joints (J1..J4, rad)
                               ▼
                    joint_view: simplified kinematics-only MuJoCo
                               │ /finger/controller/joints
                               ▼
                    display / robot_state_publisher
```

The estimator orders data by Unix acquisition stamp and plays out estimates at `now - fusion_lag_s` (default 0.20 s) so camera frames and bracketing IMU samples are fused in chronological order.

## Packages

| package | contents |
|---|---|
| `finger_bringup` | `sim.launch.py`, `real.launch.py`, `control.launch.py`, AprilTag config |
| `finger_napa` | C++ NAPA detector node (default `detector:=napa`) |
| `finger_vision` | rectified camera sources (`camera_node`) |
| `finger_joints` | CAD estimator, per-axis controller, pose controller |
| `finger_sim` | MuJoCo bench, tag renderer, trajectory, display, accuracy |

## Build and Run

```bash
cd ros2_ws
docker compose up -d ros
docker exec -it finger-ros bash -lc '/ws/ros2_ws/build.sh'
```

Default `ROS_DOMAIN_ID=42`. Start `docker compose up -d agent` when using the ESP32.

Simulated bench:

```bash
docker exec -it finger-ros bash -lc \
  'source /ws/ros2_ws/install/setup.bash && \
   ros2 launch finger_bringup sim.launch.py view_mode:=headless'
```

Real camera + optional CAD display:

```bash
docker exec -it finger-ros bash -lc \
  'source /ws/ros2_ws/install/setup.bash && \
   ros2 launch finger_bringup real.launch.py \
     source:=usb device:=/dev/video0 estimator:=true \
     intrinsics:=/ws/<camera-profile>.json'
```

`view_mode` supports `headless` (default), `image` (`/finger/viz/image`), or `window`.

## Zero Capture

The NAPA detector is the default in `real.launch.py`. After the camera and
detector are running with the finger stationary and motors disarmed:

```bash
ssh finger-ros 'cd /ws/ros2_ws && python3 capture_zero_napa.py \
  --out /ws/simulation/results/physical-motion/napa-zero-$(date -u +%Y%m%dT%H%M%SZ) --apply'
```

It captures all five tags and four IMUs, backs up the old zero files under the
result directory, rewrites `calibration/2026-11-30/j{1..4}/zero.json` and the
manifest source metadata, and validates all four `Calibration` objects. Without
`--apply` it captures and reports but writes nothing. Restart
`control.launch.py` afterwards so the controllers load the new files.

### Launch Arguments

- `sim.launch.py`: `repo`, `view_mode`, `render3d`, `camera_hz`, `marker_layout`, `fusion_lag_s` (0.20), `manifest`, `imu_mount`, `description`, `tags_config`, `joints_config`.
- `real.launch.py`: `repo`, `source` (`usb` | `jetson-stamped` | `jetson` | `jetson-tcp` | `jetson-udp` | `file` | `gst` | `ros`), `device`, `file`, `gst_pipeline`, `intrinsics` (required), `frame_id` (`camera_optical_frame`), `width`, `height`, `fps`, `loop`, `stamp_delay_s`, `input_image_topic`, `marker_layout`, `fusion_lag_s`, `view_mode`, `camera`, `estimator` (`false`), `robot_state_publisher`, `manifest`, `imu_mount`, `description`, `detector` (`napa` | `apriltag`), `napa_min_tag_px` (20), `napa_threads` (4), `tags_config`, `joints_config`.

## Acceptance Test & Recording

```bash
docker exec -it finger-ros bash -lc '/ws/ros2_ws/test_sim.sh'
# optional: test_sim.sh [duration_s] [warmup_s]
```

Checks header stamp alignment, independent joint motion, per-joint p95 error <= 2° after a 4 s warmup, and >= 90% controller availability at 50 Hz. Set `FINGER_TEST_RENDER3D=false` to skip offscreen rendering.

Record and analyze a bag:

```bash
docker exec -it finger-ros bash -lc '/ws/ros2_ws/record.sh run1'
docker exec -it finger-ros bash -lc 'python3 /ws/ros2_ws/analyze_bag.py /ws/ros2_ws/bags/run1'
```

## Topics

| topic | type | producer | notes |
|---|---|---|---|
| `/finger/camera/image_rect` | `sensor_msgs/Image` | hardware_sim / camera_node | rectified, reliable, `camera_optical_frame` |
| `/finger/camera/camera_info` | `sensor_msgs/CameraInfo` | same | same stamp/frame as image |
| `/finger/tags` | `apriltag_msgs/AprilTagDetectionArray` | apriltag_ros | copies image header |
| `/finger/imu/link1..4` | `sensor_msgs/Imu` | hardware_sim / firmware | 100 Hz, best effort, `linkN_imu` |
| `/finger/joints` | `sensor_msgs/JointState` | joint_estimator | 50 Hz CAD J1..J4 radians |
| `/finger/controller/joints` | `sensor_msgs/JointState` | joint_view | applied simplified-model state |
| `/finger/sim/ground_truth` | `sensor_msgs/JointState` | hardware_sim | sim truth, 50 Hz |
| `/finger/sim/motors/command` | `sensor_msgs/JointState` | joint_trajectory | sim only, J1..J4 rad |
| `/finger/sim/motor/J1..J4` | `std_msgs/Float64` | sim operator | sim only |
| `/finger/sim/arm` | `std_msgs/Bool` | sim driver / operator | sim only |
| `/finger/sim/stop` | `std_srvs/Trigger` | operator | sim only |
| `/finger/motor/J1..J4` | `std_msgs/Float64` | joint controllers | real only; model rad; NaN releases |
| `/finger/pose/target` | `std_msgs/Float64MultiArray` | operator | J1..J4 FWD-positive deg; NaN skips |
| `/finger/pose/setpoint` | `sensor_msgs/JointState` | pose controller | J1..J4 rad; stamp is command ID |
| `/finger/pose/stop` | `std_msgs/Bool` | operator | `true` releases group and calls `/finger/stop` |
| `/finger/pose/status` | `std_msgs/String` | pose controller | status JSON |
| `/finger/pose/result` | `std_msgs/String` | pose controller | last terminal result; transient-local |
| `/finger/jN/target_status` | `std_msgs/String` | joint controllers | per-axis JSON (`blocked`/`resumed`) |
| `/finger/motors/state` | `sensor_msgs/JointState` | firmware | 20 Hz, dead-reckoned model |
| `/finger/motors/armed` | `std_msgs/Bool` | firmware | best effort, arm latch |
| `/finger/motors/fault` | `std_msgs/Bool` | firmware | best effort, fault latch |
| `/finger/arm` | `std_msgs/Bool` | pose controller / operator | real only |
| `/finger/stop` | `std_srvs/Trigger` | operator | real only |
| `/finger/viz/image` | `sensor_msgs/Image` | joint_view | `view_mode:=image` |

## References

- `apriltag_ros` (Jazzy): <https://index.ros.org/p/apriltag_ros/#jazzy>
- AprilTag: <https://github.com/AprilRobotics/apriltag>
- AprilTag 36h11 images: <https://github.com/AprilRobotics/apriltag-imgs>
