# Bench Bring-Up (Real Hardware)

The real bench runs with **pure IMU feedback by default**: no camera, no AprilTags, and no
Jetson are required. The ESP32-S3 micro-ROS agent publishes the four link gyros, and
`imu_chain` integrates them through the CAD chain. `control.launch.py` starts that chain plus
the four per-joint controllers, the pose controller, and the pose planner.

```
firmware / micro-ROS agent
  /finger/imu/link1..4 (100 Hz)                  /finger/motors/state, armed, fault
            │                                    /finger/stop (service)
            ▼                                                 │
  imu_chain (finger_joints)                                   │
    /finger/imu_chain/state  (J1..J4 rad, FWD)                │
    /finger/imu_chain/diagnostics                             │
            │                                                 │
            ▼                                                 │
  control.launch.py (feedback:=imu, default)                  │
    j1_controller … j4_controller ── /finger/motor/J1..J4 ────┘
      /finger/jN/estimate, /finger/jN/diagnostics, /finger/jN/target_status
    pose_controller
      /finger/pose/target, /finger/pose/stop, /finger/pose/status, /finger/pose/result
      /finger/pose/setpoint
    pose_planner
```

The legacy AprilTag/IMU fusion is still available with `feedback:=vision` (see
[§4](#4-legacy-vision-feedback-optional)); it needs the camera/detector provider from
`real.launch.py`.

## 1. Build & Agent Setup

```bash
cd ros2_ws
docker compose up -d ros agent
ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros '/ws/ros2_ws/build.sh'
```

Use the host's existing `~/.ssh/config` alias `finger-ros` (`root@127.0.0.1:2222`) for commands in the ROS container. The repository is mounted at `/ws`. For an interactive shell use `ssh finger-ros`; for automation use `ssh -T` and bound individual probes with `timeout` on the remote side. For example:

```bash
ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros '
  export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  source /ws/ros2_ws/install/setup.bash &&
  timeout 5 ros2 topic list --no-daemon'
```

Set `ROS_DOMAIN_ID=42` and `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` in all sessions (Fast DDS is required for `/finger/stop` Trigger replies). Keep the host and ESP32 on NTP.

`real.launch.py` (vision feedback only) uses the C++ NAPA detector by default (`detector:=napa`,
`napa_min_tag_px:=20`, `napa_threads:=4`). Pass `detector:=apriltag` to use the
previous `apriltag_ros` backend. NAPA publishes the same `/finger/tags`
contract and preserves the image stamp.

Build/flash firmware if needed:

```bash
python3 tools/fingerctl.py remote-build --project firmware/microros_esp32s3
python3 tools/fingerctl.py fetch --project firmware/microros_esp32s3 --artifacts-dir artifacts/esp32s3_n16r8
./agent.sh start
./agent.sh status
```

## 2. Control Launch (Pure IMU, Default)

Keep the base fixed as calibrated and the finger **stationary** for at least 0.4 s.
Startup uses measured gravity relative to the saved `zero.json` values, not the assumption
that the current pose is straight. The archived signed gyro pulses specify each installed
hinge direction. No camera is needed. `/finger/imu_chain/state` reports relative angles at
50 Hz in bench FWD coordinates. The planner converts them to CAD coordinates for display.

```bash
ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros '
  export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  source /ws/ros2_ws/install/setup.bash
  ros2 launch finger_bringup control.launch.py'
```

This is read-only by default. Pass `bench_motors:=true` to enable the calibrated bench travel
ranges (J1: -90..90°, J2: -10..30°, J3: 0..90°, J4: -90..90°), or override individual axes:

```bash
ros2 launch finger_bringup control.launch.py bench_motors:=true
ros2 launch finger_bringup control.launch.py j2_travel_deg:="-10 30"
```

Nothing arms the motors or commands motion by itself: a target (`/finger/pose/target` or
`/finger/jN/target_deg`) is still required, and the firmware arm latch is still operator
controlled. `start_real.sh` (below) is the convenience wrapper; it passes `bench_motors:=true`
explicitly, and `BENCH_MOTORS=false ./start_real.sh` starts the same stack read-only.

`start_real.sh` runs from the host and starts the containers, the micro-ROS agent, and the
control launch inside `finger-ros`. The default is pure IMU and never contacts the Jetson:

```bash
cd ros2_ws
./start_real.sh              # pure IMU feedback
./start_real.sh --vision     # legacy camera + AprilTag feedback
BENCH_MOTORS=false ./start_real.sh
```

`FINGER_FEEDBACK=imu|vision` is equivalent to the flags. On exit the script stops only the
processes belonging to this stack (`finger_bringup`, `imu_chain`, `joint_controller`,
`pose_controller`, `pose_planner`, and in vision mode the camera/detector nodes); unrelated ROS
sessions are left alone.

### Launch arguments (`control.launch.py`)

| argument | default | meaning |
|---|---|---|
| `feedback` | `imu` | `imu` = pure IMU chain (no camera/tags); `vision` = legacy AprilTag/IMU fusion |
| `imu_mount` | `<repo>/simulation/imu_mount_cad_20261123.json` | sensor-to-body mounts for `imu_chain` (`feedback:=imu`) |
| `repo` | `/ws` | repository root inside container |
| `ref` | `<repo>/ros2_ws/calibration/2026-11-30` | calibration directory (zero references; `--ref` for `imu_chain`) |
| `manifest` | `<repo>/simulation/models/manifest.json` | ordered J1..J4 hinge names |
| `bench_motors` | `false` | enable bench travel on J1..J4 |
| `j1_travel_deg` .. `j4_travel_deg` | empty | per-axis `"LOW HIGH"` override |
| `planner` | `true` | start the CAD-model pose planner/visualizer |
| `planner_mode` | `headless` | `headless`, `image`, or `window` |

## 3. Estimate & Pose Control

`imu_chain` publishes `/finger/imu_chain/state` (`sensor_msgs/JointState`, reliable, depth 5,
50 Hz): `name` is `['J1','J2','J3','J4']`, `position` is radians relative to the mechanical-zero
reference with FWD positive, `velocity` is rad/s, an unavailable axis is `NaN`, and
`header.stamp` is the Unix-nanosecond time of the synchronized sample. Diagnostics are published
separately on `/finger/imu_chain/diagnostics` (`diagnostic_msgs/DiagnosticArray`).

Each `jN_controller --imu-chain` consumes that state only — no tags, camera info, or individual
IMU subscriptions — and publishes `/finger/jN/estimate` at 50 Hz (`fused` with `source=imu_chain`,
or `NaN` when unavailable) and `/finger/jN/diagnostics`. The pose controller, pose planner,
verified travel gates, segment limits, release-on-stale behavior, and pose topics are unchanged.

Send an absolute pose goal (J1..J4 in FWD-positive degrees, `.nan` to skip/release an axis):

```bash
ros2 topic pub --once /finger/pose/target \
  std_msgs/msg/Float64MultiArray '{data: [30.0, 0.0, 30.0, 30.0]}'
```

When disarmed, `pose_controller` validates the goal, publishes `/finger/arm = true`, waits for
`armed=true` & `fault=false`, then dispatches `/finger/pose/setpoint` at 20 Hz. Axes release
upon arrival (no PID hold).

Inspect results and emergency stop:

```bash
ros2 topic echo --once /finger/pose/result std_msgs/msg/String --qos-durability transient_local
ros2 topic pub --once /finger/pose/stop std_msgs/msg/Bool '{data: true}'
```

## 4. Legacy Vision Feedback (Optional)

Vision feedback keeps the previous AprilTag/IMU behavior. Start a camera/vision provider
(Terminal A), then `control.launch.py feedback:=vision` (Terminal B). `real.launch.py` is
unchanged.

USB camera:

```bash
ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros '
  export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  source /ws/ros2_ws/install/setup.bash
  ros2 launch finger_bringup real.launch.py \
    source:=usb device:=/dev/video0 \
    intrinsics:=/ws/<measured-usb-camera-profile>.json'
```

Timestamped Jetson camera over SSH:

- **Wired Ethernet convention**: Jetson Nano connects directly to the host wired NIC (`enp45s0`) as a DHCP client. The host wired connection (`finger-jetson-direct`) must run in NetworkManager DHCP server mode (`ipv4.method=shared`, `192.168.50.1/24`). If host port `53` is already bound (e.g. by a local DNS/proxy), add `port=0` to `/etc/NetworkManager/dnsmasq-shared.d/no-dns.conf` so `dnsmasq` serves DHCP without binding DNS. Check the assigned IP in `/var/lib/NetworkManager/dnsmasq-enp45s0.leases`.

```bash
JETSON_IP=<jetson-dhcp-ip>  # e.g. from /var/lib/NetworkManager/dnsmasq-enp45s0.leases
ssh "wyyyz@$JETSON_IP" 'timedatectl status'
scp simulation/scripts/stream_jetson_stamped.py "wyyyz@$JETSON_IP:~/stream_jetson_stamped.py"
ssh -tt -o ExitOnForwardFailure=yes -L 127.0.0.1:18082:127.0.0.1:8082 "wyyyz@$JETSON_IP" 'exec python3 -u ~/stream_jetson_stamped.py'

# In finger-ros:
ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros '
  export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  source /ws/ros2_ws/install/setup.bash
  ros2 launch finger_bringup real.launch.py \
    source:=jetson-stamped device:=127.0.0.1:18082 fps:=6.0 \
    intrinsics:=/ws/ros2_ws/calibration/2026-11-30/camera-jetson-1632x1232.json'
```

Then, in a third session, launch the control plane with `feedback:=vision`:

```bash
ros2 launch finger_bringup control.launch.py feedback:=vision
```

Keep both hosts NTP-synchronized (`timedatectl status`). On this bench the Jetson uses the host's `finger-ntp` service on UDP/123 via USB (`192.168.55.100`) or wired Ethernet (`192.168.50.1`). The sender converts each camera pipeline PTS to Unix time. Per-frame clock exchange corrects the remaining offset; transport RTT above 20 ms is rejected. PTS is not a hardware exposure measurement. AprilTag must preserve the image stamp: do not subtract detection latency again or set `stamp_delay_s`. `angle_at_capture_rad` and `capture_error_rad` in diagnostics indicate a matched IMU history sample.

To recapture all four mechanical zeros with NAPA, keep the finger stationary and
the motors disarmed, then run:

```bash
ssh -T -o BatchMode=yes finger-ros 'cd /ws/ros2_ws && \
  python3 capture_zero_napa.py \
  --out /ws/simulation/results/physical-motion/napa-zero-$(date -u +%Y%m%dT%H%M%SZ) --apply'
```

The tool writes the four `zero.json` files and the manifest source metadata,
and keeps a backup under the new result directory. Restart `control.launch.py`
afterwards so the controllers load the new zeros. This is the only supported way to
change the calibration JSON; the launch files never rewrite it.

### Legacy vision estimate behavior

Each `jN_controller` publishes `/finger/jN/estimate` at 50 Hz (`fused`, `optical`, or `NaN` when unavailable) and `/finger/jN/diagnostics`. The initial stationary tag pair sets the absolute angle. During motion, `fused` tracks the IMU alone (`vision_update=gyro_tracking`); delayed video cannot change the angle or gyro bias. Frames stamped within 1.1 s of the last axis speed above 1°/s are excluded from drift correction. This settling interval covers the observed Jetson delay, not a measured exposure timestamp. After settling, offsets within 5° are left alone; larger offsets require three consistent observations before correction.

Feedback requires a fresh gyro and visible tags. Each segment uses IMU feedback and releases at 10° of travel, 400 ms, or the braking threshold, whichever comes first (checked every 50 ms; these are not mechanical limits). During motion only a verified capture stamp permits an angle comparison, against interpolated history at that instant. A discrepancy above 12°, missing history for a stamped frame or vision age above 0.65 s stops driving. Receipt-stamped video is not used for dynamic angle comparison. After release, the controller waits for settling and three distinct consistent tag frames before correcting again. Arrival requires the fused estimate within tolerance (default 2.5°) and the median optical angle within 5° of target. The 20 s goal deadline releases the axis instead of holding a stale target.

## 5. Usage Limits

- **Fixed base.** `imu_chain` assumes `base` does not move. Bumping or rotating the mount
  corrupts every joint angle because all link gyros share the same base motion.
- **Low confidence near gravity parallel.** A joint whose hinge axis is (nearly) parallel to
  gravity has little gravity projection to observe; pure gyro integration drifts there and the
  reported angle may be `NaN` or degrade. Avoid slow moves in that pose and re-reference by
  restarting stationary at mechanical zero.
- **Startup static.** A gap over 90 ms invalidates the missing link and all distal joints.
  Hold still to reinitialize the upstream portion. The planner requires four valid angles.
  If startup is near a gravity singularity, move away from it manually with power disconnected.
- **No motor auto-enable.** Neither `imu_chain` nor `control.launch.py` arms the motors or
  publishes motion by itself. The launch is read-only unless `bench_motors:=true` or per-axis
  travel is passed, and motion additionally requires an operator target and the firmware arm
  latch. `start_real.sh` enables the bench travel explicitly; use `BENCH_MOTORS=false` for a
  read-only start.
- **Travel gates stay in force.** `--verified-travel-deg` limits and the pose controller's
  validation are unchanged in IMU mode; they are not mechanical limits.

## 6. Troubleshooting

- **Launch aborts in preflight**: Check the zero, pulse, manifest and IMU mount JSON paths or set `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` when enabling motor travel.
- **`/finger/imu_chain/state` is missing or NaN**: Check `/finger/imu/link1..4`, the micro-ROS agent, and that the node was started with the finger stationary. Restart it at mechanical zero.
- **Pose rejected**: Axis has no travel enabled, target out of bounds, firmware faulted/disarmed timeout (~3 s), or stale feedback.
- **STOP unconfirmed**: Ensure `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` is set in all ROS sessions.
