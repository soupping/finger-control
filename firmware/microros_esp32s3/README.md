# micro-ROS firmware for the finger (ESP32-S3 N16R8)

Standalone PlatformIO project: publishes four MPU6050/6500 IMUs over two hardware I2C buses (`Wire` GPIO8/9 and `Wire1` GPIO6/7, 400 kHz, 50 Hz serial polling, no TCA9548A) via micro-ROS (WiFi UDP) and drives four TB6612-controlled joints with independent absolute model targets.

## Topics and Services

| entity | type | notes |
|---|---|---|
| `/finger/imu/link1` … `/finger/imu/link4` | `sensor_msgs/msg/Imu` | 50 Hz per link (dual 400 kHz I2C, 100 kHz init), best effort; `frame_id` `link1_imu`…`link4_imu`; `orientation_covariance[0] = -1`; stamped with acquisition time (`offset + esp_timer_get_time()`); suppressed before NTP sync; on-board `ImuGuard` drops out-of-band spikes and resets the affected I2C bus + sensors after two consecutive ≥ 2 g / ≤ 0.25 g anomalies |
| `/finger/imu/status` | `std_msgs/msg/UInt32MultiArray` | ~1 Hz, best effort, depth 1; 16-element `data` (`link1..link4` × `[state, address, who, sequence]`), published even before NTP sync |
| `/finger/motor/J1` … `/finger/motor/J4` | `std_msgs/msg/Float64` | reliable, depth 1; absolute target in motor-model radians (`M4=J1, M1=J2, M3=J3, M2=J4`); `NaN` releases that axis; `±Inf` / out-of-range rejected |
| `/finger/motors/state` | `sensor_msgs/msg/JointState` | 20 Hz, best effort, depth 1; `J1..J4` dead-reckoned model positions [rad]; suppressed before NTP sync |
| `/finger/motors/armed` | `std_msgs/msg/Bool` | best effort, depth 1; arm latch, published on change and at 1 Hz |
| `/finger/motors/fault` | `std_msgs/msg/Bool` | best effort, depth 1; fault latch, published on change and at 1 Hz |
| `/finger/arm` | `std_msgs/msg/Bool` | reliable, depth 1; `true` = arm, `false` = stop + disarm |
| `/finger/stop` | `std_srvs/srv/Trigger` | immediate stop, disarms, clears fault |

Node name: `finger_esp32`, `ROS_DOMAIN_ID=42`.

`/finger/imu/status` `state` codes: `0` ok, `1` waiting, `2` bus init error, `3` no ACK, `4` reserved, `5` WHO_AM_I read error, `6` wrong WHO_AM_I, `7` config error, `8` sample read error, `9` accel norm anomaly.

### Time Base & Watchdog

- **NTP**: Performs one SNTP sync on startup (`cfg::NTP_SERVERS`) and freezes `offset = unix - monotonic` for the boot. Before sync completes, IMU/motor-state publishing and arming are disabled.
- **Per-axis 150 ms watchdog**: Each `/finger/motor/JN` axis has an independent 150 ms receipt timeout; silence releases only that axis while keeping the arm latch and other axes active. Host controllers should re-send targets at >= ~7 Hz (host uses 20 Hz).
- **Arming**: Boots disarmed. `/finger/arm = true` re-references targets to the current modeled pose; repeated `true` while armed is a no-op. Use Fast DDS (`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`) when calling `/finger/stop`.
- **Liveness**: 3 consecutive missed agent pings (or 10 s+ when disarmed) trigger disconnect and disarm.

## Build & Flash

Local PlatformIO:

```bash
cd firmware/microros_esp32s3
pio run -e esp32s3_n16r8
```

Remote build & flash via `tools/fingerctl.py`:

```bash
python3 tools/fingerctl.py remote-build
python3 tools/fingerctl.py fetch
python3 tools/fingerctl.py flash --port /dev/serial/by-id/... --motor-power-off
```

`remote-build` syncs via `rsync -a` (including `include/network_config.local.h`) to `/home/wyyyz/WS/stm32-platformio/finger-control/firmware/microros_esp32s3`.

Host unit test for `JointServo`:

```bash
cd firmware/microros_esp32s3
g++ -std=c++17 -Wall -Wextra -Isrc -Iinclude \
  test/test_joint_servo.cpp src/joint_servo.cpp -o /tmp/test_joint_servo && /tmp/test_joint_servo
```

## Configuration

Copy and fill in the gitignored network config before deploying:

```bash
cd firmware/microros_esp32s3/include
cp network_config.example.h network_config.local.h
```

`network_config.local.h` sets `FINGER_WIFI_SSID`, `FINGER_WIFI_PASSWORD`, `FINGER_AGENT_IP`, and `FINGER_NTP_SERVERS` (3 slots, `""` for unused). Pinout, IMU mapping, motor mapping/signs, PWM duty, watchdog, and cadences are in `include/config.h`.

## Agent & Smoke Checks

```bash
docker run -it --rm --net=host -e ROS_DOMAIN_ID=42 microros/micro-ros-agent:jazzy udp4 --port 8888 -v4
```

```bash
export ROS_DOMAIN_ID=42
ros2 node list
ros2 topic hz /finger/imu/link1 --qos-reliability best_effort
ros2 topic echo /finger/imu/status
ros2 topic hz /finger/motors/state --qos-reliability best_effort
ros2 topic pub --once /finger/arm std_msgs/msg/Bool "{data: true}"
ros2 topic pub --once /finger/motor/J1 std_msgs/msg/Float64 "{data: 0.1}"
ros2 topic pub --once /finger/motor/J1 std_msgs/msg/Float64 "{data: .nan}"
RMW_IMPLEMENTATION=rmw_fastrtps_cpp ros2 service call /finger/stop std_srvs/srv/Trigger
```
