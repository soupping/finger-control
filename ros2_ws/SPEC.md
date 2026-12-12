# ROS 2 Interface Specification

All nodes run in `finger-ros` (ROS 2 Jazzy, host networking). Messages use Unix UTC acquisition stamps (`/clock` is not used); consumers order data by `header.stamp`.

## Frames

`base` → `link1` → `link2` → `link3` → `link4` → `tcp`

`camera_optical_frame` is the rectified camera optical frame.

## IMU Chain (`imu_chain`, Default Feedback)

`imu_chain` (package `finger_joints`) is the default real-hardware feedback source. It needs only
`/finger/imu/link1..4`; no camera, tags, or capture stamps are used.

```bash
imu_chain --ref <calibration-dir> --manifest <manifest.json> --imu-mount <imu-mount.json>
```

| topic | type | QoS | contract |
|---|---|---|---|
| `/finger/imu_chain/state` | `sensor_msgs/JointState` | reliable, depth 5 | 50 Hz; `name` = `['J1','J2','J3','J4']`; `position` in rad relative to the mechanical-zero reference, FWD positive; `velocity` in rad/s; `NaN` = unavailable; `header.stamp` = Unix-ns time of the synchronized sample |
| `/finger/imu_chain/diagnostics` | `diagnostic_msgs/DiagnosticArray` | — | separate chain health/status |

`--ref` is the calibration directory (`calibration/2026-11-30`), `--manifest` supplies the CAD
chain, and `--imu-mount` supplies each link's `R_body_sensor`. The node assumes a fixed `base`,
requires a stationary startup, and loses confidence when a hinge axis is nearly parallel
to gravity. The archived pulse axes and static accelerometer vectors refine nominal mounts.
Initialization uses the stored zero, not a reset at the current pose. Below a gravity lever
of 0.25 the axis cannot initialize; after initialization it propagates by gyro instead.
The planner consumes this synchronized vector and converts bench-positive angles to the
opposite CAD sign for `/finger/controller/joints` and the MuJoCo view. Motion targets
remain bench-positive. A missing link and all downstream joints are reported as `NaN`;
the upstream joints can still initialize independently, but no incomplete whole-finger pose
is published by the planner. The estimator never arms or enables a motor.

## Camera & Detections

| topic | type | QoS | contract |
|---|---|---|---|
| `/finger/camera/image_rect` | `sensor_msgs/Image` | reliable | rectified image, `camera_optical_frame` |
| `/finger/camera/camera_info` | `sensor_msgs/CameraInfo` | reliable | identical `header.stamp` and `frame_id` as image |
| `/finger/tags` | `apriltag_msgs/AprilTagDetectionArray` | — | `finger_napa` (default) or `apriltag_ros` 3.4.0 (36h11); copies image header and corners in upstream AprilTag order |

`real.launch.py` requires a measured `intrinsics` JSON for built-in sources. USB uses V4L2 buffer timestamps when available; legacy Jetson H.264 uses receive time minus `stamp_delay_s`. `jetson-stamped` publishes the clock-mapped source PTS on `/finger/camera/capture_stamp` (`builtin_interfaces/Time`, reliable) and in the image and CameraInfo headers. Tag detections must carry that same stamp. `camera:=false` expects an external provider on the same topics.

## Marker Layout

`marker_layout` JSON (empty string uses manifest markers):

```json
{
  "markers": [
    {
      "id": 1,
      "body": "link1",
      "marker_size_m": 0.014,
      "T_body_marker": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    }
  ]
}
```

At least one marker must be on `base`. Offline zero-reference captures convert via:
`T_body_marker = inverse(T_base_body(q_zero)) @ T_base_baseTag @ T_baseTag_marker`.

## Joint Estimator (`joint_estimator`, CAD Display)

Used by `sim.launch.py` and `real.launch.py estimator:=true`; the control plane does not run it. Inputs: `/finger/tags`, `camera_info`, `manifest`, `marker_layout`, `/finger/imu/link1..4`, `imu_mount`.
Output: `/finger/joints` (`sensor_msgs/JointState`, `J1..J4` in rad, frame `base`).

1. Full-chain reprojection of visible marker corners with `soft_l1` loss, seeded from previous solution.
2. Rejects frames if RMSE > `max_reprojection_px`, Jacobian is rank-deficient, or an unobservable joint's sigma > 3°.
3. Differential-gyro fusion: each link's gyro is rotated into body frame, projected onto the hinge axis, and parent projection is subtracted.
4. Played out at `now - fusion_lag_s`, clamped to manifest range, published at `publish_hz`.

| parameter | default | meaning |
|---|---|---|
| `manifest` | `simulation/models/manifest.json` | CAD chain, bodies, axes, limits |
| `marker_layout` | `""` | marker JSON (empty = manifest) |
| `imu_mount` | `simulation/imu_mount_cad_20261123.json` | `R_body_sensor` per link |
| `fusion_lag_s` | `0.20` | playout lag in `(0, 1)` s |
| `min_decision_margin` | `20.0` | AprilTag decision-margin gate |
| `max_reprojection_px` | `2.0` | per-marker corner RMSE gate |
| `publish_hz` | `50.0` | output rate |

## Display & Ground Truth

- `/finger/controller/joints` (`joint_view`): applies `/finger/joints` to a simplified kinematics-only MuJoCo model for `robot_state_publisher` / visualization, preserving input headers.
- `/finger/sim/ground_truth` (`hardware_sim`): MuJoCo truth at 50 Hz (`qpos`, `qvel`) for verification only.

## Control Launch

`control.launch.py` defaults to `feedback:=imu`: it starts `imu_chain` and every
`joint_controller` with `--imu-chain`, so the controllers consume only
`/finger/imu_chain/state` (plus motor state and pose/direct targets) and publish the same
per-axis `/finger/jN/estimate`, `/finger/jN/diagnostics`, and `/finger/jN/target_status` topics.
`feedback:=vision` starts the legacy controllers that subscribe to tags, camera info, capture
stamps, and individual IMUs. Both modes keep `pose_controller` and the optional `pose_planner`,
and both keep motor output opt-in (`bench_motors:=true` or per-axis `jN_travel_deg`).

## Commands

Simulated (`/finger/sim/*`) and real (`/finger/*`) command namespaces are separate:

| path | topic | type | notes |
|---|---|---|---|
| sim | `/finger/sim/motors/command` | `sensor_msgs/JointState` | `J1..J4` rad, reliable depth 1 |
| sim | `/finger/sim/motor/J1..J4` | `std_msgs/Float64` | per-axis target |
| sim | `/finger/sim/arm` | `std_msgs/Bool` | arm / disarm |
| sim | `/finger/sim/stop` | `std_srvs/Trigger` | stop and disarm |
| real | `/finger/motor/J1..J4` | `std_msgs/Float64` | absolute motor-model rad; `NaN` releases |
| real | `/finger/arm` | `std_msgs/Bool` | arm / disarm |
| real | `/finger/stop` | `std_srvs/Trigger` | stop and disarm |
| real | `/finger/pose/target` | `std_msgs/Float64MultiArray` | J1..J4 FWD-positive deg; `NaN` skips |
| real | `/finger/pose/setpoint` | `sensor_msgs/JointState` | rad, stamp = command ID; 20 Hz |
| real | `/finger/pose/stop` | `std_msgs/Bool` | `true` releases group & calls `/finger/stop` |

## Verification (`test_sim.sh` / `analyze_bag.py`)

`test_sim.sh` runs `sim.launch.py view_mode:=headless` and verifies:
- Image, `CameraInfo`, and AprilTag detections share Unix stamps and `camera_optical_frame`.
- All four IMUs publish Unix stamps.
- Ground truth moves every joint >= 2° peak-to-peak independently.
- After a 4 s warmup over 14 s of motion, `/finger/controller/joints` vs interpolated truth has per-joint p95 error <= 2° and >= 90% availability at 50 Hz.
