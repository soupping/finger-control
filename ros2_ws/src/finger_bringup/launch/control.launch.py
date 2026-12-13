"""Supervised joint-control launch: starts the feedback source, j1..j4 joint_controller nodes,
and pose_controller.

Feedback defaults to the pure-IMU ``imu_chain`` node (no camera, no tags). Pass
``feedback:=vision`` for the legacy AprilTag/IMU fusion, which then also needs the
camera/detector provider from ``real.launch.py``. Motor output stays opt-in; pass
``bench_motors:=true`` or ``jN_travel_deg:="LOW HIGH"`` to enable it (requires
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
    """Return the tracked (zero, trials) pair for each joint."""
    return {
        1: (ref / "j1/zero.json",
            [ref / "j1/pulse-fwd.json",
             ref / "j1/pulse-rev.json"]),
        2: (ref / "j2/zero.json",
            [ref / "j2/pulse-fwd.json",
             ref / "j2/pulse-rev.json"]),
        3: (ref / "j3/zero.json",
            [ref / "j3/pulse-fwd.json",
             ref / "j3/pulse-rev.json"]),
        4: (ref / "j4/zero.json",
            [ref / "j4/pulse-fwd.json",
             ref / "j4/pulse-rev.json",
             ref / "j4/pulse-big-fwd.json"]),
    }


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
    # This mirrors the interval guard in both nodes. It is not a mechanical
    # limit for any axis: it only rejects a nonsensical or non-zero-crossing
    # interval before the node would reject it.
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

    repo = Path(value("repo")).expanduser()
    ref = Path(value("ref")).expanduser()
    manifest = Path(value("manifest")).expanduser()
    imu_mount = Path(value("imu_mount")).expanduser()
    feedback = value("feedback")
    control_mode = value("control_mode").strip() or ("pid" if feedback == "imu" else "segment")
    if control_mode not in ("pid", "segment"):
        raise RuntimeError(f"control_mode must be 'pid' or 'segment', got {control_mode!r}")
    if control_mode == "pid" and feedback != "imu":
        raise RuntimeError("control_mode:=pid requires feedback:=imu")
    bench = value("bench_motors") == "true"
    travel = {
        joint: (_parse_travel(f"j{joint}_travel_deg", value(f"j{joint}_travel_deg"))
                or (BENCH_TRAVEL[joint] if bench else None))
        for joint in (1, 2, 3, 4)
    }
    calibrations = _calibrations(ref)
    inputs = [path for zero, trials in calibrations.values() for path in (zero, *trials)] + [manifest]
    if feedback == "imu":
        inputs.append(imu_mount)
    _preflight(inputs)

    actuating = [joint for joint, interval in travel.items() if interval is not None]
    if actuating and os.environ.get("RMW_IMPLEMENTATION") != REQUIRED_RMW:
        raise RuntimeError(
            "motor control needs Fast DDS for the firmware STOP service: "
            f"export RMW_IMPLEMENTATION={REQUIRED_RMW} in every session "
            "(current environment: "
            f"{os.environ.get('RMW_IMPLEMENTATION', '<unset>')}); "
            "leave bench_motors false and omit all travel overrides for read-only estimation")

    nodes = []
    if feedback == "imu":
        nodes.append(Node(
            package="finger_joints", executable="imu_chain",
            arguments=["--ref", str(ref), "--manifest", str(manifest),
                       "--imu-mount", str(imu_mount)],
            output="screen"))
    for joint in (1, 2, 3, 4):
        zero, trials = calibrations[joint]
        arguments = ["--joint", str(joint), "--zero", str(zero)]
        if feedback == "imu":
            # Inertial feedback ignores the archived pulse trials: the motor sign
            # comes from the zero reference and the verified travel is explicit.
            arguments += ["--imu-chain", "--control-mode", control_mode]
        else:
            for trial in trials:
                arguments += ["--trial", str(trial)]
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
                     "imu_chain": feedback == "imu",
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
            description=(
                "tracked calibration directory (zero references for imu_chain; "
                "pulse trials only for feedback:=vision)")),
        DeclareLaunchArgument(
            "manifest",
            default_value=PathJoinSubstitution(
                [repo, "simulation/models/manifest.json"]),
            description=(
                "manifest supplying the ordered J1..J4 hinge names")),
        DeclareLaunchArgument(
            "imu_mount",
            default_value=PathJoinSubstitution([repo, IMU_MOUNT]),
            description=(
                "sensor-to-body mount JSON for imu_chain (feedback:=imu only)")),
        DeclareLaunchArgument(
            "feedback", default_value="imu", choices=["imu", "vision"],
            description=(
                "imu = pure IMU chain (no camera/tags); "
                "vision = legacy AprilTag/IMU fusion from real.launch.py")),
        DeclareLaunchArgument(
            "control_mode", default_value="", choices=["", "pid", "segment"],
            description=(
                "empty = pid for feedback:=imu and segment for feedback:=vision; "
                "pid runs continuous 50 Hz PID with simultaneous 4-axis coordination")),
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
