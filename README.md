# finger-control

单指四轴控制：ESP32-S3 + micro-ROS 采集四路 IMU、驱动四个电机；ROS 2 Jazzy 用相邻 AprilTag 和 IMU 估计关节角。总姿态节点接收一组绝对角度，各轴按最新反馈逐步运动，到位释放，不做 PID 保持。

## 无硬件验证

台架标定资料保存在 [`ros2_ws/calibration/2026-11-30/`](ros2_ws/calibration/2026-11-30/)：

```bash
cd ros2_ws
docker compose up -d ros
ssh finger-ros '/ws/ros2_ws/build.sh'
ssh finger-ros 'source /ws/ros2_ws/install/setup.bash && cd /ws && python3 -m pytest -q ros2_ws/src/finger_joints/test'
ssh finger-ros 'FINGER_TEST_RENDER3D=false /ws/ros2_ws/test_sim.sh'
```

`finger-ros` 是容器的 SSH 别名（宿主机 `root@127.0.0.1:2222`），也可在 `ros2_ws/` 下用 `docker compose exec ros bash` 进入容器执行。仿真使用独立的 `/finger/sim/*` 话题。

## ESP32-S3 固件

固件工程位于 `firmware/microros_esp32s3/`：

```bash
python3 tools/fingerctl.py remote-build --project firmware/microros_esp32s3
python3 tools/fingerctl.py fetch --project firmware/microros_esp32s3 --artifacts-dir artifacts/microros_esp32s3
# 断开电机 VM 5V 后烧录：
python3 tools/fingerctl.py flash --project firmware/microros_esp32s3 --artifacts-dir artifacts/microros_esp32s3 --port /dev/serial/by-id/... --motor-power-off
```

构建机可通过 `--host`、`--remote-dir`、`--remote-pio`、`--remote-core-dir` 指定。烧录前按[固件说明](firmware/microros_esp32s3/README.md)配置 `network_config.local.h`。电气映射为 J1→M4、J2→M1、J3→M3、J4→M2。

## 实物控制

按 [ROS 实物启动说明](ros2_ws/BRINGUP.md) 启动 micro-ROS Agent、相机/AprilTag 和控制节点。`control.launch.py` 默认只读，启用原台架行程可加 `bench_motors:=true`。

在 `finger-ros` 容器中发送姿态目标：

```bash
source /ws/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 topic pub --once /finger/pose/target std_msgs/msg/Float64MultiArray '{data: [0.0, 0.0, 0.0, 0.0]}'
```

角度按 J1–J4 排列，单位为度，正号为 FWD，`.nan` 跳过并释放该轴。`/finger/pose/state` 发布实测关节角（弧度）。

```bash
ros2 topic echo /finger/pose/result std_msgs/msg/String --qos-durability transient_local
# 急停：
ros2 topic pub --once /finger/pose/stop std_msgs/msg/Bool '{data: true}'
```

更多说明见 [ROS 接口与仿真](ros2_ws/README.md)。`simulation/models/` 和 CAD 文件用于模型重建，`esp32_hand/` 为硬件工程文件。

## MediaPipe 手指识别 → 仿真（通用 OpenCV 入口）

已迁移 `finger_selection.py`、`hand_simulation.py`、`hand_tracking.py` 与对应回归测试（支持笔记本摄像头、有线手机虚拟摄像头 `/dev/videoX`、本地视频及网络流 `--source`）。

### Linux 环境准备（`uv`）

```bash
chmod +x tools/setup_hand.sh && ./tools/setup_hand.sh
# 笔记本摄像头预览：
simulation/hand/.venv/bin/python hand_tracking.py --source 0
# 有线连接安卓手机摄像头（如 scrcpy --video-source=camera --v4l2-sink=/dev/video2）：
simulation/hand/.venv/bin/python hand_tracking.py --source /dev/video2 --simulate
```

### Windows 环境准备（Pixi）

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\setup_hand.ps1
.\tools\.tools\pixi.exe run -m simulation/hand/pixi.toml track
.\tools\.tools\pixi.exe run -m simulation/hand/pixi.toml teleop
```

**单指选择与操作**：仅伸出一根目标手指、其余四指收拢保持约 `0.25 s`，随后横向左右往返挥动 `3` 个完整来回锁定；锁定后 `R` 重选、`Q`/`Esc` 退出，丢失跟踪立即输出 `stop`。

回归测试：

```bash
PYTHONPATH=. simulation/.pixi/envs/default/bin/python tools/tests/test_hand_simulation.py -v
PYTHONPATH=. simulation/.pixi/envs/default/bin/python tools/tests/test_finger_selection.py -v
```
