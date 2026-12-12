# Bench Bring-Up (Real Hardware)

Real-hardware control uses three parts: a camera/vision provider, the ESP32-S3 micro-ROS agent/firmware, and `control.launch.py` (four `joint_controller` nodes + `pose_controller`).

```
camera/vision provider (Terminal A)                firmware / micro-ROS agent
  /finger/camera/image_rect + camera_info            /finger/imu/link1..4
  /finger/tags                                       /finger/motors/state, armed, fault
            │                                        /finger/stop (service)
            ▼                                                 │
  control.launch.py (Terminal B)                              │
    j1_controller … j4_controller  ── /finger/motor/J1..J4 ──┘
      /finger/jN/estimate, /finger/jN/diagnostics, /finger/jN/target_status
    pose_controller
      /finger/pose/target, /finger/pose/stop, /finger/pose/status, /finger/pose/result
      /finger/pose/setpoint
```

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

`real.launch.py` uses the C++ NAPA detector by default (`detector:=napa`,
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

## 2. Camera & Vision Provider (Terminal A)

USB camera:

```bash
ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros '
  export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  source /ws/ros2_ws/install/setup.bash
  ros2 launch finger_bringup real.launch.py \
    source:=usb device:=/dev/video0 \
    intrinsics:=/ws/<measured-usb-camera-profile>.json'
```

Timestamped Jetson camera over SSH (use this path for feedback):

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
afterwards so the controllers load the new zeros.

## 3. Control Launch (Terminal B)

```bash
ssh -T -o BatchMode=yes -o ConnectTimeout=5 finger-ros '
  export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  source /ws/ros2_ws/install/setup.bash
  ros2 launch finger_bringup control.launch.py'
```

Default is read-only. Pass `bench_motors:=true` to enable the calibrated bench travel ranges (J1: -90..90°, J2: -10..30°, J3: 0..90°, J4: -90..90°), or override individual axes:

```bash
ros2 launch finger_bringup control.launch.py j2_travel_deg:="-10 30"
```

| argument | default | meaning |
|---|---|---|
| `repo` | `/ws` | repository root inside container |
| `ref` | `<repo>/ros2_ws/calibration/2026-11-30` | calibration directory |
| `manifest` | `<repo>/simulation/models/manifest.json` | ordered J1..J4 hinge names |
| `bench_motors` | `false` | enable bench travel on J1..J4 |
| `j1_travel_deg` .. `j4_travel_deg` | empty | per-axis `"LOW HIGH"` override |

## 4. Estimate & Pose Control

Each `jN_controller` publishes `/finger/jN/estimate` at 50 Hz (`fused`, `optical`, or `NaN` when unavailable) and `/finger/jN/diagnostics`. The initial stationary tag pair sets the absolute angle. During motion, `fused` tracks the IMU alone (`vision_update=gyro_tracking`); delayed video cannot change the angle or gyro bias. Frames stamped within 1.1 s of the last axis speed above 1°/s are excluded from drift correction. This settling interval covers the observed Jetson delay, not a measured exposure timestamp. After settling, offsets within 5° are left alone; larger offsets require three consistent observations before correction.

Feedback requires a fresh gyro and visible tags. Each segment uses IMU feedback and releases at 10° of travel, 400 ms, or the braking threshold, whichever comes first (checked every 50 ms; these are not mechanical limits). During motion only a verified capture stamp permits an angle comparison, against interpolated history at that instant. A discrepancy above 12°, missing history for a stamped frame or vision age above 0.65 s stops driving. Receipt-stamped video is not used for dynamic angle comparison. After release, the controller waits for settling and three distinct consistent tag frames before correcting again. Arrival requires the fused estimate within tolerance (default 2.5°) and the median optical angle within 5° of target. The 20 s goal timeout still applies. Optical-only estimates are display-only.

Send an absolute pose goal (J1..J4 in FWD-positive degrees, `.nan` to skip/release an axis):

```bash
ros2 topic pub --once /finger/pose/target \
  std_msgs/msg/Float64MultiArray '{data: [30.0, 0.0, 30.0, 30.0]}'
```

When disarmed, `pose_controller` validates the goal, publishes `/finger/arm = true`, waits for `armed=true` & `fault=false`, then dispatches `/finger/pose/setpoint` at 20 Hz. Axes release upon arrival (no PID hold).

Inspect results and emergency stop:

```bash
ros2 topic echo --once /finger/pose/result std_msgs/msg/String --qos-durability transient_local
ros2 topic pub --once /finger/pose/stop std_msgs/msg/Bool '{data: true}'
```

## 5. Troubleshooting

- **Launch aborts in preflight**: Check the missing calibration JSON path or set `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` when enabling motor travel.
- **Estimates are NaN / stale**: Check camera stamps, `/finger/tags`, `/finger/imu/linkN`, NTP sync, or whether the parent joint is moving.
- **Pose rejected**: Axis has no travel enabled, target out of bounds, firmware faulted/disarmed timeout (~3 s), or stale feedback.
- **STOP unconfirmed**: Ensure `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` is set in all ROS sessions.
