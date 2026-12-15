# Repository Guidelines

## Project Overview

`finger-control` drives a four-joint robotic finger with ESP32-S3 firmware and ROS 2 Jazzy. Use standalone MuJoCo for hardware-free experiments and MediaPipe for single-finger teleoperation.

## Architecture & Data Flow

- **Bench:** `src/main.cpp` in the firmware publishes four IMU streams over micro-ROS. `imu_chain.py` synchronizes them into `/finger/imu_chain/state`. `pose_controller.py` validates group targets and renews setpoints for four `joint_controller.py` instances. Coordinated PID is the default; `segment` is optional.
- **Units:** `/finger/pose/target` takes absolute J1–J4 degrees, FWD positive. `NaN` releases that axis. ROS `JointState.position` uses radians. `/finger/motors/state` is a model estimate, not encoder feedback.
- **Teleoperation:** `hand_tracking.py` feeds landmarks to `finger_selection.py`. `hand_simulation.py` maps the locked finger to targets for `finger_sim.run`. Send only the latest target; stop immediately on tracking loss.

## Key Directories

- `simulation/finger_sim/`: standalone MuJoCo model, estimation and pulse control. Keep simulator ground truth out of controller inputs.
- `ros2_ws/src/`: `finger_joints` owns feedback and control; the **separate** `finger_sim` package owns the ROS pose planner. Run each from its own environment to avoid import collisions.
- `firmware/microros_esp32s3/`: PlatformIO project. `tools/` at repository root contains `fingerctl.py`, dashboard and relay scripts.

## Development Commands

From the repository root on Linux, choose the relevant workflow:

```bash
(cd simulation && pixi run build-model && pixi run demo-stop)
(cd simulation && pixi run test-scene)

bash tools/setup_hand.sh  # recreates simulation/hand/.venv and verifies the model
simulation/hand/.venv/bin/python hand_tracking.py --source 0 --simulate
PYTHONPATH=. simulation/hand/.venv/bin/python tools/tests/test_finger_selection.py -v

(cd firmware/microros_esp32s3 && pio run -e esp32s3_n16r8)
```

For ROS, run from `ros2_ws/` on the host:

```bash
docker compose up -d ros
docker compose exec ros bash /ws/ros2_ws/build.sh
docker compose exec ros bash -lc 'source /ws/ros2_ws/install/setup.bash && cd /ws && python3 -m pytest -q ros2_ws/src/finger_joints/test ros2_ws/src/finger_sim/test'
```

No repository-wide lint task is configured. The documented `ros2_ws/test_sim.sh` is absent.

## Code Conventions & Common Patterns

Use four-space Python indentation, `snake_case` functions, `PascalCase` classes and unit suffixes such as `_deg`, `_rad`, `_ns`. Firmware C++ uses two spaces and `camelCase` methods.

Pass timestamps and calibration into stateful logic explicitly. Follow `HandObservation` and `SelectionFrame` for immutable inputs and results. Keep I/O in adapters and ROS callbacks. Reject invalid configuration before spawning nodes; preserve stale-feedback, fault and expired-lease stops.

## Important Files

- `ros2_ws/src/finger_bringup/launch/control.launch.py` defines current launch options. It defaults to read-only IMU feedback. **`ros2_ws/start_real.sh` enables motors by default** and stops matching processes even with `--read-only`. Do not use it for routine checks.
- `simulation/models/manifest.json` defines joint order. `ros2_ws/calibration/2026-11-30/` holds bench zeros and verified IMU mounts. Check `INTERFACE.txt` for BLE and HTTP payloads.

## Runtime/Tooling Preferences

Linux simulation uses `simulation/pixi.toml` (Python 3.11); Linux tracking uses `uv` (3.12). Windows tracking uses `tools/setup_hand.ps1` and `simulation/hand/pixi.toml` (Pixi, 3.12). ROS mounts the repository at `/ws`; motor control requires `rmw_fastrtps_cpp`.

Keep credentials in ignored `include/network_config.local.h` beside the firmware template. Never flash with motor power connected.

## Testing & QA

Use `unittest` in `simulation/tests/` and `tools/tests/`, pytest in the ROS container, and host C++17 checks in the firmware `test/` directory. For example, from the firmware project:

```bash
g++ -std=c++17 -Isrc -Iinclude test/test_joint_servo.cpp src/joint_servo.cpp -o /tmp/test_joint_servo && /tmp/test_joint_servo
```

No coverage percentage is enforced. Add deterministic regressions for changed behavior, especially unit conversion, tracking loss and stale feedback. Use `QT_QPA_PLATFORM=offscreen` for headless GUI tests.
