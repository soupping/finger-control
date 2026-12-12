"""Real-hardware camera, AprilTag 36h11, and optional CAD estimator/display launch."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def _as_bool(value):
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _launch_setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    tags_config = value("tags_config")
    joints_config = value("joints_config")
    camera = Node(
        package="finger_vision", executable="camera_node", output="screen",
        condition=IfCondition(LaunchConfiguration("camera")),
        parameters=[{
            "source": value("source"),
            "device": value("device"),
            "file": value("file"),
            "gst_pipeline": value("gst_pipeline"),
            "intrinsics": value("intrinsics"),
            "frame_id": value("frame_id"),
            "width": int(value("width")),
            "height": int(value("height")),
            "fps": float(value("fps")),
            "loop": _as_bool(value("loop")),
            "stamp_delay_s": float(value("stamp_delay_s")),
            "input_image_topic": value("input_image_topic"),
        }])
    description = Node(
        package="robot_state_publisher", executable="robot_state_publisher",
        arguments=[value("description")], output="log",
        condition=IfCondition(LaunchConfiguration("robot_state_publisher")),
        remappings=[("joint_states", "/finger/controller/joints")])
    if value("detector") == "napa":
        detector = Node(
            package="finger_napa", executable="napa_detector_node", name="napa_detector",
            output="screen",
            parameters=[{
                "min_tag_px": int(value("napa_min_tag_px")),
                "threads": int(value("napa_threads")),
                "image_topic": "/finger/camera/image_rect",
                "detections_topic": "/finger/tags",
            }])
    else:
        detector = Node(
            package="apriltag_ros", executable="apriltag_node", name="apriltag",
            output="screen", parameters=[tags_config],
            remappings=[("image_rect", "/finger/camera/image_rect"),
                        ("camera_info", "/finger/camera/camera_info"),
                        ("detections", "/finger/tags")])
    estimator = Node(
        package="finger_joints", executable="joint_estimator", output="screen",
        condition=IfCondition(LaunchConfiguration("estimator")),
        parameters=[joints_config, {
            "manifest": value("manifest"),
            "marker_layout": value("marker_layout"),
            "imu_mount": value("imu_mount"),
            "fusion_lag_s": float(value("fusion_lag_s")),
        }])
    viewer = Node(
        package="finger_sim", executable="joint_view", output="screen",
        condition=IfCondition(LaunchConfiguration("estimator")),
        parameters=[{"manifest": value("manifest"),
                     "mode": value("view_mode")}])
    return [camera, description, detector, estimator, viewer]


def generate_launch_description():
    share = get_package_share_directory("finger_bringup")
    repo = LaunchConfiguration("repo")
    declared = [
        DeclareLaunchArgument("repo", default_value="/ws"),
        DeclareLaunchArgument("source", default_value="usb",
                              choices=["usb", "jetson", "jetson-tcp", "jetson-udp", "jetson-stamped",
                                       "file", "gst", "ros"]),
        DeclareLaunchArgument("device", default_value="/dev/video0"),
        DeclareLaunchArgument("file", default_value=""),
        DeclareLaunchArgument("gst_pipeline", default_value=""),
        DeclareLaunchArgument(
            "intrinsics", default_value="",
            description="measured finger-camera-intrinsics-1 JSON for internal capture; "
                        "required, no nominal fallback"),
        DeclareLaunchArgument("frame_id", default_value="camera_optical_frame"),
        DeclareLaunchArgument("width", default_value="960"),
        DeclareLaunchArgument("height", default_value="720"),
        DeclareLaunchArgument("fps", default_value="8.0"),
        DeclareLaunchArgument("loop", default_value="true"),
        DeclareLaunchArgument("stamp_delay_s", default_value="0.0",
                              description="explicit constant latency correction, seconds"),
        DeclareLaunchArgument("input_image_topic", default_value="/camera/image_raw",
                              description="raw image topic for source:=ros"),
        DeclareLaunchArgument("marker_layout", default_value="",
                              description="measured marker JSON; empty = manifest markers"),
        DeclareLaunchArgument("fusion_lag_s", default_value="0.20",
                              description="CAD playout lag, seconds"),
        DeclareLaunchArgument("view_mode", default_value="headless",
                              choices=["headless", "image", "window"]),
        DeclareLaunchArgument("camera", default_value="true",
                              description="false = external provider owns image_rect+camera_info"),
        DeclareLaunchArgument("estimator", default_value="false",
                              description="true = CAD estimator + joint_view display; "
                                          "off for the camera/detector provider used by control.launch.py"),
        DeclareLaunchArgument("robot_state_publisher", default_value="true"),
        DeclareLaunchArgument(
            "manifest",
            default_value=PathJoinSubstitution([repo, "simulation/models/manifest.json"])),
        DeclareLaunchArgument(
            "imu_mount",
            default_value=PathJoinSubstitution(
                [repo, "simulation/imu_mount_cad_20261123.json"])),
        DeclareLaunchArgument(
            "description",
            default_value=PathJoinSubstitution([repo, "simulation/models/finger.urdf"])),
        DeclareLaunchArgument("detector", default_value="napa", choices=["napa", "apriltag"],
                              description="AprilTag detector backend"),
        DeclareLaunchArgument("napa_min_tag_px", default_value="20",
                              description="NAPA minimum tag side in pixels"),
        DeclareLaunchArgument("napa_threads", default_value="4",
                              description="NAPA worker threads (1..16)"),
        DeclareLaunchArgument("tags_config",
                              default_value=os.path.join(share, "config", "tags36h11.yaml")),
        DeclareLaunchArgument("joints_config",
                              default_value=os.path.join(share, "config", "joints.yaml")),
    ]
    return LaunchDescription(declared + [
        OpaqueFunction(function=_launch_setup),
    ])
