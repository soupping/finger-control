"""MuJoCo hardware simulation node publishing simulated IMUs, camera frames, and ground truth."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from std_msgs.msg import Bool, Float64
from std_srvs.srv import Trigger

from .contract import (JOINT_NAMES, SIM_ARM_TOPIC, SIM_ARMED_TOPIC,
                       SIM_COMMAND_TOPIC, SIM_FAULT_TOPIC, SIM_MOTOR_TOPIC,
                       SIM_STATE_TOPIC,
                       SIM_STOP_SERVICE, command_qos, validate_command)
from .tags import draw_quad, marker_bitmap


def _model_path(stored, manifest_path):
    """Manifest paths are absolute; the repo is mounted at /ws in the container."""
    path = Path(stored)
    if path.exists():
        return path
    return Path(manifest_path).parent / path.name


def _transform(rotation, translation):
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


class HardwareSim(Node):
    def __init__(self):
        super().__init__("mujoco_hardware_sim")
        here = Path(__file__).resolve()
        root = here.parents[4]
        self.declare_parameter("manifest", str(root / "simulation/models/manifest.json"))
        self.declare_parameter("mjcf", "")
        self.declare_parameter("imu_mount", str(root / "simulation/imu_mount_cad_20261123.json"))
        self.declare_parameter("imu_hz", 100.0)
        self.declare_parameter("camera_hz", 10.0)
        self.declare_parameter("truth_hz", 50.0)
        self.declare_parameter("physics_substeps", 10)
        self.declare_parameter("width", 960)
        self.declare_parameter("height", 720)
        # Leave room for the base and distal tags (including their quiet
        # zones) over the trajectory, while keeping the link tags large.
        self.declare_parameter("camera_pull", 0.80)
        self.declare_parameter("render3d", True)
        self.declare_parameter("seed", 7)
        self.declare_parameter("mount_error_deg", 2.0)
        self.declare_parameter("gyro_bias_rad_s", 0.01)
        p = lambda name: self.get_parameter(name).value
        self.manifest = json.loads(Path(p("manifest")).read_text())
        self.mount = json.loads(Path(p("imu_mount")).read_text())
        mjcf = p("mjcf") or str(
            Path(p("manifest")).with_name(Path(self.manifest["mjcf_path"]).name))
        self.model = mujoco.MjModel.from_xml_path(str(_model_path(mjcf, p("manifest"))))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(int(p("seed")))
        self.width, self.height = int(p("width")), int(p("height"))
        self.bridge = CvBridge()
        self.camera_frame = "camera_optical_frame"

        # Physics runs at the configured IMU rate; the substep count keeps the
        # integration period exact instead of rounding the step count.
        self.imu_hz = max(1e-3, float(p("imu_hz")))
        self.substeps = max(1, int(p("physics_substeps")))
        self.model.opt.timestep = 1.0 / (self.imu_hz * self.substeps)

        # The real mounts are hand-measured: move the model's IMU sites to the
        # measured frame and offset (with a small mount error), then let
        # MuJoCo's gyro/accelerometer sensors do the lever-arm kinematics.
        mount_sigma = np.radians(float(p("mount_error_deg")))
        mount_by_joint = {int(str(channel["joint"])[1:]): channel
                          for channel in self.mount["channels"]}
        imu_meta = {int(str(imu["joint"])[1:]): imu
                    for imu in self.manifest.get("imus", [])}
        self.gyro_bias = {}
        self.imu_noise = {}
        for joint in range(1, 5):
            channel = mount_by_joint.get(joint)
            if channel is None:
                rotation = np.eye(3)
                offset = np.zeros(3)
                self.get_logger().warn(f"no IMU mount for J{joint}; using identity")
            else:
                error = cv2.Rodrigues(self.rng.normal(0.0, mount_sigma, 3))[0]
                rotation = np.asarray(channel["R_body_sensor"], dtype=float) @ error
                offset = np.asarray(channel.get(
                    "offset_body_m", channel.get("T_body_sensor_offset_m", [0.0, 0.0, 0.0])),
                    dtype=float)
            self.gyro_bias[joint] = self.rng.normal(
                0.0, float(p("gyro_bias_rad_s")), 3)
            meta = imu_meta.get(joint, {})
            self.imu_noise[joint] = (
                float(meta.get("gyro_noise_std_rad_s", 0.004)),
                float(meta.get("accel_noise_std_m_s2", 0.03)))
            site_id = self.model.site(f"imu_j{joint}").id
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            self.model.site_pos[site_id] = offset
            self.model.site_quat[site_id] = quat
        # Runtime site edits are not visible to kinematics until the model
        # constants are rebuilt.
        mujoco.mj_setConst(self.model, self.data)

        self._set_camera_pull(float(p("camera_pull")))
        self.k, self.dist, self.world_from_camera_cv = self._camera()
        self.camera_from_world = np.linalg.inv(self.world_from_camera_cv)
        self.camera_name = self.manifest["camera"]["name"]
        self.markers = {int(marker["id"]): marker for marker in self.manifest["markers"]}
        self.body_of = {int(marker["id"]): marker["body"]
                        for marker in self.manifest["markers"]}

        self.target = np.zeros(4)
        self.limits = [(float(joint["range_rad"][0]), float(joint["range_rad"][1]))
                       for joint in self.manifest["joints"]]
        self.armed = False
        self.last_cmd = -1e9
        self.qpos_index = [self.model.joint(f"J{j}").qposadr[0] for j in range(1, 5)]
        self.dof_index = [self.model.joint(f"J{j}").dofadr[0] for j in range(1, 5)]

        self.create_subscription(JointState, SIM_COMMAND_TOPIC, self.on_command,
                                 command_qos())
        self.create_subscription(Bool, SIM_ARM_TOPIC, self.on_arm, 1)
        # Per-joint targets, same hold semantics as the firmware: each joint
        # keeps its last target until STOP. The first one auto-arms.
        for j in range(1, 5):
            self.create_subscription(
                Float64, SIM_MOTOR_TOPIC.format(j),
                lambda msg, j=j: self.on_motor_target(j, msg), 1)
        self.state_pub = self.create_publisher(JointState, SIM_STATE_TOPIC, 10)
        self.armed_pub = self.create_publisher(Bool, SIM_ARMED_TOPIC, 10)
        self.fault_pub = self.create_publisher(Bool, SIM_FAULT_TOPIC, 10)
        self.auto_armed = False
        self.create_service(Trigger, SIM_STOP_SERVICE, self.on_stop)
        self.imu_pubs = {j: self.create_publisher(Imu, f"/finger/imu/link{j}",
                                                  qos_profile_sensor_data)
                         for j in range(1, 5)}
        # Reliable: apriltag_ros subscribes reliable and silently drops
        # best-effort publishers.
        camera_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.image_pub = self.create_publisher(
            Image, "/finger/camera/image_rect", camera_qos)
        self.info_pub = self.create_publisher(
            CameraInfo, "/finger/camera/camera_info", camera_qos)
        self.truth_pub = self.create_publisher(
            JointState, "/finger/sim/ground_truth",
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))

        self.renderer = None
        self.render3d = bool(p("render3d"))
        global_ = self.model.vis.global_
        global_.offwidth = max(global_.offwidth, self.width)
        global_.offheight = max(global_.offheight, self.height)

        # Rendering takes tens of milliseconds under OSMesa; doing it on the
        # executor thread would starve the 100 Hz IMU timer.  Physics stays on
        # the main thread, rendering reads a private copy of the state.
        self.render_data = mujoco.MjData(self.model)
        self.state_lock = threading.Lock()
        self.render_period = 1.0 / max(1e-3, float(p("camera_hz")))
        self.render_stop = threading.Event()
        self.render_thread = threading.Thread(target=self._render_loop, daemon=True)
        self.create_timer(1.0 / self.imu_hz, self.imu_tick)
        self.create_timer(1.0 / max(1e-3, float(p("truth_hz"))), self.truth_tick)
        self.create_timer(1.0 / 20.0, self.motor_state_tick)
        self.render_thread.start()
        self.get_logger().info("hardware sim up (disarmed; call /finger/sim/arm)")

    # ---------------------------------------------------------------- helpers
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _set_camera_pull(self, pull):
        name = self.manifest["camera"]["name"]
        camera_id = self.model.camera(name).id
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        if pull >= 1.0:
            return
        base = data.body("base").xpos
        tip = data.site(self.manifest["tcp"]["site_name"]).xpos
        target = 0.5 * (base + tip)
        position = np.array(self.model.cam_pos[camera_id], dtype=float)
        new_position = target + (position - target) * pull
        look = target - new_position
        look /= np.linalg.norm(look)
        z_axis = -look
        up = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(up, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.array([1.0, 0.0, 0.0])
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rotation = np.column_stack([x_axis, y_axis, z_axis])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        self.model.cam_pos[camera_id] = new_position
        self.model.cam_quat[camera_id] = quat

    def _camera(self):
        """Intrinsics and extrinsics of the camera actually used for rendering."""
        name = self.manifest["camera"]["name"]
        camera_id = self.model.camera(name).id
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        fovy = float(self.model.cam_fovy[camera_id])
        fy = 0.5 * self.height / np.tan(np.radians(fovy) * 0.5)
        k = np.array([[fy, 0.0, self.width / 2.0],
                      [0.0, fy, self.height / 2.0],
                      [0.0, 0.0, 1.0]])
        dist = np.zeros(5)
        # MuJoCo cameras look down -z with +y up; the CV frame is +z forward,
        # +y down.
        flip = np.diag([1.0, -1.0, -1.0])
        rotation = data.cam_xmat[camera_id].reshape(3, 3) @ flip
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = rotation
        world_from_camera[:3, 3] = data.cam_xpos[camera_id]
        return k, dist, world_from_camera

    # ------------------------------------------------------------------ input
    def on_arm(self, msg: Bool):
        armed = bool(msg.data)
        if armed == self.armed:
            return
        self.armed = armed
        if not self.armed:
            self.target = np.zeros(4)
            self.last_cmd = -1e9
        self.get_logger().info("armed" if self.armed else "disarmed")

    def on_stop(self, request, response):
        self.armed = False
        self.target = np.zeros(4)
        self.last_cmd = -1e9
        response.success = True
        response.message = "stopped"
        self.get_logger().info("stopped")
        return response

    def on_motor_target(self, j, msg: Float64):
        if not self.auto_armed:
            self.auto_armed = True
            self.armed = True
            self.get_logger().info("auto-arm: first per-joint target")
        if not self.armed or not np.isfinite(msg.data):
            return
        low, high = self.limits[j - 1]
        self.target[j - 1] = float(np.clip(msg.data, low, high))
        self.last_cmd = self._now()

    def motor_state_tick(self):
        stamp = self._stamp()
        with self.state_lock:
            positions = [float(self.data.qpos[address]) for address in self.qpos_index]
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = list(JOINT_NAMES)
        msg.position = positions
        self.state_pub.publish(msg)
        self.armed_pub.publish(Bool(data=bool(self.armed)))
        self.fault_pub.publish(Bool(data=False))

    def on_command(self, msg: JointState):
        if not self.armed:
            return
        now = self._now()
        positions, reason = validate_command(msg, now)
        if positions is None:
            self.get_logger().warn(
                f"rejected motor command: {reason}", throttle_duration_sec=1.0)
            return
        self.target = np.array([float(np.clip(value, low, high))
                                for value, (low, high)
                                in zip(positions, self.limits)])
        self.last_cmd = now

    # --------------------------------------------------------------- physics
    def _step(self, steps):
        now = self._now()
        active = self.armed
        with self.state_lock:
            self._step_locked(steps, active)
            # mj_step leaves sensors at the pre-integration state; refresh the
            # final state so the published IMU snapshot matches the stamp.
            mujoco.mj_forward(self.model, self.data)
        return active

    def _step_locked(self, steps, active):
        for _ in range(steps):
            if active:
                for index in range(4):
                    address = self.qpos_index[index]
                    velocity = self.data.qvel[self.dof_index[index]]
                    torque = (1.2 * (self.target[index] - self.data.qpos[address])
                              - 0.05 * velocity)
                    self.data.ctrl[index] = float(np.clip(torque, -0.03, 0.03))
            else:
                self.data.ctrl[:] = 0.0
            mujoco.mj_step(self.model, self.data)

    def imu_tick(self):
        self._step(self.substeps)
        stamp = self._stamp()
        for j in range(1, 5):
            gyro = np.array(self.data.sensor(f"imu_j{j}_gyro").data, dtype=float)
            accel = np.array(self.data.sensor(f"imu_j{j}_accel").data, dtype=float)
            gyro_std, accel_std = self.imu_noise[j]
            gyro = gyro + self.gyro_bias[j] + self.rng.normal(0.0, gyro_std, 3)
            accel = accel + self.rng.normal(0.0, accel_std, 3)
            msg = Imu()
            msg.header.stamp = stamp
            msg.header.frame_id = f"link{j}_imu"
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = \
                map(float, gyro)
            msg.linear_acceleration.x, msg.linear_acceleration.y, \
                msg.linear_acceleration.z = map(float, accel)
            msg.orientation_covariance[0] = -1.0
            msg.angular_velocity_covariance[0] = gyro_std * gyro_std
            msg.angular_velocity_covariance[4] = gyro_std * gyro_std
            msg.angular_velocity_covariance[8] = gyro_std * gyro_std
            msg.linear_acceleration_covariance[0] = accel_std * accel_std
            msg.linear_acceleration_covariance[4] = accel_std * accel_std
            msg.linear_acceleration_covariance[8] = accel_std * accel_std
            self.imu_pubs[j].publish(msg)

    def truth_tick(self):
        with self.state_lock:
            stamp = self._stamp()
            positions = [float(self.data.qpos[address]) for address in self.qpos_index]
            velocities = [float(self.data.qvel[address]) for address in self.dof_index]
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = list(JOINT_NAMES)
        msg.position = positions
        msg.velocity = velocities
        self.truth_pub.publish(msg)

    # ----------------------------------------------------------------- camera
    def _render_loop(self):
        # EGL/OSMesa contexts belong to the thread that renders. Creating
        # one on the executor thread can leave it current there (EGL_BAD_ACCESS).
        if self.render3d:
            try:
                self.renderer = mujoco.Renderer(self.model, self.height, self.width)
                self.get_logger().info("offscreen renderer ready")
            except Exception as error:
                self.get_logger().warn(f"offscreen renderer unavailable: {error}")
        next_time = time.monotonic()
        try:
            while not self.render_stop.is_set():
                if self.render_stop.wait(max(0.0, next_time - time.monotonic())):
                    break
                next_time = max(next_time + self.render_period, time.monotonic())
                try:
                    self.camera_tick()
                except Exception as error:
                    self.get_logger().warn(f"render failed: {error}", throttle_duration_sec=2.0)
        finally:
            if self.renderer is not None:
                self.renderer.close()

    def camera_tick(self):
        with self.state_lock:
            # The image belongs to the state at this instant, not to the time
            # the renderer happens to finish.
            stamp = self._stamp()
            self.render_data.qpos[:] = self.data.qpos
            self.render_data.qvel[:] = self.data.qvel
            self.render_data.time = self.data.time
        mujoco.mj_forward(self.model, self.render_data)
        data = self.render_data
        if self.renderer is not None:
            self.renderer.update_scene(data, camera=self.camera_name)
            frame = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))
        else:
            frame = np.full((self.height, self.width, 3), 210, np.uint8)
        camera_from_world = self.camera_from_world
        for marker_id, marker in self.markers.items():
            body = self.body_of[marker_id]
            body_id = self.model.body(body).id
            world_from_body = _transform(data.body(body_id).xmat.reshape(3, 3),
                                         data.body(body_id).xpos)
            world_from_marker = (world_from_body
                                 @ np.asarray(marker["T_body_marker"], dtype=float))
            rotation = camera_from_world[:3, :3] @ world_from_marker[:3, :3]
            translation = (camera_from_world[:3, :3] @ world_from_marker[:3, 3]
                           + camera_from_world[:3, 3])
            if translation[2] <= 0.0:
                continue
            rvec = cv2.Rodrigues(rotation)[0]
            points = np.asarray(marker["corners_marker_m"], dtype=float)
            projected, _ = cv2.projectPoints(points, rvec, translation, self.k, self.dist)
            corners = projected.reshape(4, 2)
            side = max(np.linalg.norm(corners[1] - corners[0]),
                       np.linalg.norm(corners[3] - corners[0]))
            pixels = int(np.clip(round(4.0 * side), 96, 512))
            marker_size = float(marker.get("marker_size_m", 0.014))
            quiet = float(marker.get("quiet_zone_m", 0.25 * marker_size)) / marker_size
            draw_quad(frame, marker_bitmap(marker_id, pixels),
                      corners, quiet_ratio=quiet)
        image = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        image.header.stamp = stamp
        image.header.frame_id = self.camera_frame
        self.image_pub.publish(image)
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = self.camera_frame
        info.width, info.height = self.width, self.height
        info.k = self.k.ravel().tolist()
        info.d = self.dist.ravel().tolist()
        info.p = [self.k[0, 0], 0.0, self.k[0, 2], 0.0,
                  0.0, self.k[1, 1], self.k[1, 2], 0.0,
                  0.0, 0.0, 1.0, 0.0]
        info.distortion_model = "plumb_bob"
        self.info_pub.publish(info)


def main(argv=None):
    rclpy.init(args=argv)
    node = HardwareSim()
    try:
        rclpy.spin(node)
    finally:
        node.render_stop.set()
        node.render_thread.join()
        node.destroy_node()
        rclpy.try_shutdown()
