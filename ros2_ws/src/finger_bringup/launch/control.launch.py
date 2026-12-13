"""Supervised pure-IMU joint-control launch: starts imu_chain, j1..j4 controllers,
pose_controller, and pose_planner.

Motor output stays opt-in; pass ``bench_motors:=true`` or
``jN_travel_deg:="LOW HIGH"`` to enable it (requires
``RMW_IMPLEMENTATION=rmw_fastrtps_cpp``).
"""
import json
import os
from math import isfinite
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

CALIBRATION = "ros2_ws/calibration/2026-11-30"
IMU_MOUNT = "ros2_ws/calibration/2026-11-30/imu_mount_verified.json"
REQUIRED_RMW = "rmw_fastrtps_cpp"
BENCH_TRAVEL = {1: (-90, 90), 2: (-10, 30), 3: (0, 90), 4: (-90, 90)}


def _calibrations(ref):
    """Return the tracked zero reference for each joint."""
    return {joint: ref / f"j{joint}/zero.json" for joint in (1, 2, 3, 4)}


def _parse_travel(name, raw):
    """Parse one ``"LOW HIGH"`` launch argument; empty means read-only."""
    text = raw.strip()
    if not text:
        return None
    fields = text.split()
    if len(fields) != 2:
        raise RuntimeError(
            f"{name}:={raw!r} must be one quoted 'LOW HIGH' pair of degrees; "
            "leave it empty to keep the axis read-only")
    try:
        low, high = (float(field) for field in fields)
    except ValueError as exc:
        raise RuntimeError(
            f"{name}:={raw!r} has non-numeric travel endpoints") from exc
    if not (isfinite(low) and isfinite(high)):
        raise RuntimeError(f"{name}:={raw!r} needs finite travel endpoints")
    if not (-170 < low <= 0 <= high < 170 and low < high):
        raise RuntimeError(
            f"{name}:={raw!r} must be an increasing finite interval in degrees "
            "that contains mechanical zero: -170 < LOW <= 0 <= HIGH < 170")
    return low, high


def _preflight(paths):
    """Fail the launch before spawning anything when an input is unusable."""
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f"required JSON input is missing: {path}")
        try:
            with path.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"required JSON input is unreadable: {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise RuntimeError(
                f"required JSON input is not a JSON object: {path}")


def _fmt(value):
    """Format a degree value without exponent surprises for argparse."""
    return f"{value:.12g}"


def _launch_setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    ref = Path(value("ref")).expanduser()
    manifest = Path(value("manifest")).expanduser()
    imu_mount = Path(value("imu_mount")).expanduser()
    control_mode = value("control_mode").strip() or "pid"
    if control_mode not in ("pid", "segment"):
        raise RuntimeError(f"control_mode must be 'pid' or 'segment', got {control_mode!r}")
    bench = value("bench_motors") == "true"
    travel = {
        joint: (_parse_travel(f"j{joint}_travel_deg", value(f"j{joint}_travel_deg"))
                or (BENCH_TRAVEL[joint] if bench else None))
        for joint in (1, 2, 3, 4)
    }
    zeros = _calibrations(ref)
    _preflight(list(zeros.values()) + [manifest, imu_mount])

    actuating = [joint for joint, interval in travel.items() if interval is not None]
    if actuating and os.environ.get("RMW_IMPLEMENTATION") != REQUIRED_RMW:
        raise RuntimeError(
            "motor control needs Fast DDS for the firmware STOP service: "
            f"export RMW_IMPLEMENTATION={REQUIRED_RMW} in every session "
            "(current environment: "
            f"{os.environ.get('RMW_IMPLEMENTATION', '<unset>')}); "
            "leave bench_motors false and omit all travel overrides for read-only estimation")

    nodes = [
        Node(
            package="finger_joints", executable="imu_chain",
            arguments=["--ref", str(ref), "--manifest", str(manifest),
                       "--imu-mount", str(imu_mount)],
            output="screen"),
    ]
    for joint in (1, 2, 3, 4):
        arguments = ["--joint", str(joint), "--zero", str(zeros[joint]),
                     "--imu-chain", "--control-mode", control_mode]
        interval = travel[joint]
        if interval is not None:
            arguments += ["--verified-travel-deg",
                          _fmt(interval[0]), _fmt(interval[1])]
        nodes.append(Node(
            package="finger_joints", executable="joint_controller",
            arguments=arguments, output="screen",
            respawn=True, respawn_delay=2.0))

    pose_arguments = ["--manifest", str(manifest)]
    if control_mode == "pid":
        pose_arguments.append("--coordinated")
    for joint, interval in travel.items():
        if interval is not None:
            pose_arguments += ["--travel-deg", str(joint),
                               _fmt(interval[0]), _fmt(interval[1])]
    nodes.append(Node(
        package="finger_joints", executable="pose_controller",
        arguments=pose_arguments, output="screen",
        respawn=True, respawn_delay=2.0))
    nodes.append(Node(
        package="finger_sim", executable="pose_planner", output="screen",
        condition=IfCondition(LaunchConfiguration("planner")),
        parameters=[{"manifest": str(manifest),
                     "imu_chain": True,
                     "coordinated": control_mode == "pid",
                     "mode": value("planner_mode"),
                     "rate_hz": 15.0}]))
    return nodes


def generate_launch_description():
    repo = LaunchConfiguration("repo")
    declared = [
        DeclareLaunchArgument(
            "repo", default_value="/ws",
            description="repository root visible inside the ROS container"),
        DeclareLaunchArgument(
            "ref",
            default_value=PathJoinSubstitution([repo, CALIBRATION]),
            description="tracked calibration directory (zero references for imu_chain)"),
        DeclareLaunchArgument(
            "manifest",
            default_value=PathJoinSubstitution(
                [repo, "simulation/models/manifest.json"]),
            description="manifest supplying the ordered J1..J4 hinge names"),
        DeclareLaunchArgument(
            "imu_mount",
            default_value=PathJoinSubstitution([repo, IMU_MOUNT]),
            description="verified sensor-to-body mount JSON for imu_chain"),
        DeclareLaunchArgument(
            "control_mode", default_value="pid", choices=["pid", "segment"],
            description="pid runs continuous 50 Hz PID with 4-axis coordination"),
        DeclareLaunchArgument(
            "bench_motors", default_value="false", choices=["false", "true"],
            description="opt in to the operator-confirmed travel for all four bench axes"),
        DeclareLaunchArgument(
            "planner", default_value="true", choices=["false", "true"],
            description="start the CAD-model pose planner/visualizer"),
        DeclareLaunchArgument(
            "planner_mode", default_value="headless",
            choices=["headless", "image", "window"],
            description="pose planner display mode"),
    ]
    for joint in (1, 2, 3, 4):
        declared.append(DeclareLaunchArgument(
            f"j{joint}_travel_deg", default_value="",
            description=(
                f"independently checked J{joint} free travel as one quoted "
                "'LOW HIGH' pair in FWD-positive degrees; empty = use bench preset if enabled")))
    return LaunchDescription(declared + [OpaqueFunction(function=_launch_setup)])
