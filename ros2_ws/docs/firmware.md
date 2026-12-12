# ESP32 micro-ROS Firmware

Standalone PlatformIO project in `firmware/microros_esp32s3/`. Publishes four IMU streams and dead-reckoned motor state, and accepts independent joint targets over WiFi/UDP.

## Network & Config

| device | role |
|---|---|
| host (ROS container) | `finger-agent`, UDP 8888, host network |
| ESP32-S3 | WiFi client, agent IP = host LAN IP |
| Jetson Nano | optional, camera stream only |

`ROS_DOMAIN_ID=42` must match across container, agent, and firmware.

```bash
docker compose up -d agent
```

Copy `firmware/microros_esp32s3/include/network_config.example.h` to `network_config.local.h` (gitignored) and set `FINGER_WIFI_SSID`, `FINGER_WIFI_PASSWORD`, `FINGER_AGENT_IP`, and `FINGER_NTP_SERVERS`. Other constants (`AGENT_PORT`, `ROS_DOMAIN_ID`, `MOTOR_WATCHDOG_MS`, pinout, mappings) are in `include/config.h`.

The firmware performs one SNTP sync on startup and freezes `offset = unix - monotonic`. Before sync completes, IMU/motor-state publishing and arming are disabled.

## Build & Flash

```bash
python3 tools/fingerctl.py remote-build
python3 tools/fingerctl.py fetch
python3 tools/fingerctl.py flash --port /dev/serial/by-id/... --motor-power-off
```

Or locally with PlatformIO:

```bash
cd firmware/microros_esp32s3 && pio run -e esp32s3_n16r8
```

## Topics & Services

| name | type | direction | notes |
|---|---|---|---|
| `/finger/imu/link1..4` | `sensor_msgs/Imu` | out | 50 Hz per link (dual 400 kHz I2C, no TCA, on-board 2 g anomaly bus reset), best effort, `linkN_imu`, Unix stamps |
| `/finger/motors/state` | `sensor_msgs/JointState` | out | 20 Hz, best effort, dead-reckoned model (`J1..J4` rad) |
| `/finger/motors/armed` | `std_msgs/Bool` | out | best effort, arm latch |
| `/finger/motors/fault` | `std_msgs/Bool` | out | best effort, fault latch |
| `/finger/motor/J1..J4` | `std_msgs/Float64` | in | reliable depth 1; absolute model rad; `NaN` releases |
| `/finger/arm` | `std_msgs/Bool` | in | reliable depth 1; `true` arms, `false` disarms |
| `/finger/stop` | `std_srvs/Trigger` | service | immediate stop and disarm (use Fast DDS) |

- Boots disarmed; `/finger/arm = true` re-references targets to current modeled pose.
- Per-axis 150 ms receipt watchdog releases only the silent axis.
- Simulated (`/finger/sim/*`) and real (`/finger/*`) command namespaces are separate; stop the sim before running real hardware so `/finger/imu/*` topics don't collide.

## Verify

```bash
export ROS_DOMAIN_ID=42
ros2 topic hz /finger/imu/link1 --qos-reliability best_effort
ros2 topic echo /finger/motors/state --qos-reliability best_effort
ros2 topic echo /finger/motors/armed --qos-reliability best_effort
ros2 topic pub --once /finger/arm std_msgs/msg/Bool "{data: true}"
ros2 topic pub --once /finger/motor/J1 std_msgs/msg/Float64 "{data: 0.1}"
ros2 topic pub --once /finger/motor/J1 std_msgs/msg/Float64 "{data: .nan}"
RMW_IMPLEMENTATION=rmw_fastrtps_cpp ros2 service call /finger/stop std_srvs/srv/Trigger
```
