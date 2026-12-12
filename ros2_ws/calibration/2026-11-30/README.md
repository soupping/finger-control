# Finger Bench Calibration (2026-11-30)

Tracked projection of the J1..J4 AprilTag/IMU bench calibration (`control.launch.py` default `ref`). Contains the fields read by `Calibration` in `ros2_ws/src/finger_joints/finger_joints/single_joint_fusion.py`; `manifest.json` records source paths and SHA-256 checksums.

## Files

| Tracked file | Source under `simulation/results/` |
| --- | --- |
| `j1/zero.json` | `physical-motion/napa-zero-20261212T111231Z/raw.json` |
| `j1/pulse-fwd.json` | `physical-motion/ros-apriltag-zero-20261129-150210/trials/recheck-j1-1.json` |
| `j1/pulse-rev.json` | `physical-motion/ros-apriltag-zero-20261129-150210/trials/recheck-j1--1.json` |
| `j2/zero.json` | `physical-motion/napa-zero-20261212T111231Z/raw.json` |
| `j2/pulse-fwd.json` | `physical-motion/ros-apriltag-zero-20261129-150210/trials/recheck-j2-1.json` |
| `j2/pulse-rev.json` | `physical-motion/ros-apriltag-zero-20261129-150210/trials/recheck-j2--1.json` |
| `j3/zero.json` | `physical-motion/napa-zero-20261212T111231Z/raw.json` |
| `j3/pulse-fwd.json` | `physical-motion/ros-apriltag-zero-20261129-150210/direct-trials/map-j3-1.json` |
| `j3/pulse-rev.json` | `physical-motion/ros-apriltag-zero-20261129-150210/direct-trials/map-j3--1.json` |
| `j4/zero.json` | `physical-motion/napa-zero-20261212T111231Z/raw.json` |
| `j4/pulse-fwd.json` | `physical-motion/ros-apriltag-zero-20261129-150210/direct-trials/j4-1.json` |
| `j4/pulse-rev.json` | `physical-motion/ros-apriltag-zero-20261129-150210/direct-trials/j4--1.json` |
| `j4/pulse-big-fwd.json` | `physical-motion/ros-apriltag-zero-20261129-150210/direct-trials/big-j4-1.json` |
| `camera-jetson-1632x1232.json` | `jetson-camera-intrinsics.json` |

## Projection Summary

- **Zero capture**: NAPA 0.6.2, `min_tag_px=20`, 4 threads, all five tags and four IMUs; NAPA corners are converted to upstream AprilTag order before solving. The four `zero.json` files share the raw capture above.
- **Shared zero (J1, J3, J4)**: camera intrinsics, selected `imu.linkN` gyro bias and gravity, selected `tags.ID` size and `T_id0_from_tag`.
- **J2 zero**: camera intrinsics, `imu.link{1,2}` bias/gravity, `vision.black_side_m` (IDs 1, 2), and `T_ID1_from_ID2`.
- **Pulses**: trial metadata and child link gyro rows within `(switch_ns - 0.65 s, stop_ns + 0.45 s)`.
