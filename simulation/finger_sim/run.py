"""``python -m finger_sim.run`` -- single-finger closed-loop pulse simulation demo.

Examples:
    python -m finger_sim.run --headless --output results/demo
    python -m finger_sim.run --viewer
    python -m finger_sim.run --headless --tcp-target 0.05 0.10 0.20
    python -m finger_sim.run --headless --interactive
    python -m finger_sim.run --headless --schedule sched.json
    python -m finger_sim.run --headless --calibrate --reference-pose-deg 0 0 0 0 --perturb-mounts --output results/calibrated
    python -m finger_sim.run --headless --identify-motors --identify-only --reference-pose-deg 0 0 0 0 --plant-channel-joints 2 0 3 1 --plant-direction-signs -1 1 -1 1 --output results/identify-motors

Exit codes:
    0: converged / explicitly stopped
    2: estimation failure
    3: model inconsistency
    4: infeasible TCP IK
    5: goal unreached
    6: calibration failed or rejected
    7: user target out of range
    8: motor identification/profile failure
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import queue
import shlex
import sys
import threading
import time
import weakref
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PKG_DIR = Path(__file__).resolve().parent
SIM_DIR = PKG_DIR.parent

from . import control as _control
from . import estimation as est
from .calibration import (CalibrationSession, apply_simulated_mount_errors)
from .control import Observation, PositionIK, PulseController
from .kinematics import Kinematics
from .model import build_model
from .motor_mapping import MotorIdentificationSession, MotorMapping

DEFAULT_SECONDS = 20.0
DEFAULT_TARGET_DEG = (6.0, -6.0, 6.0, 6.0)
DEFAULT_CAMERA_HZ = 30.0
DEFAULT_SEED = 20261026
EXIT_OK, EXIT_ESTIMATION, EXIT_MODEL, EXIT_IK = 0, 2, 3, 4
EXIT_UNREACHED, EXIT_CALIBRATION, EXIT_INVALID_TARGET = 5, 6, 7
EXIT_MOTOR_MAPPING = 8

TRACE_COLUMNS = (
    ["t_s", "goal_rel_s", "occluded"]
    + [f"q_true_deg_{i + 1}" for i in range(4)]
    + [f"q_est_deg_{i + 1}" for i in range(4)]
    + [f"err_deg_{i + 1}" for i in range(4)]
    + [f"ctrl_dir_{i + 1}" for i in range(4)]
    + ["state", "pulse_motor", "pulse_dir", "pulse_remaining_s",
       "status", "camera_calibrated", "obs_rank", "ids", "pix_rmse_px",
       "tcp_true_x_m", "tcp_true_y_m", "tcp_true_z_m", "tcp_est_err_mm"]
)


class TargetRejected(ValueError):
    """User-supplied joint target outside manifest software bounds."""


class CalibrationStageError(RuntimeError):
    def __init__(self, reason, snapshot, stage):
        super().__init__(reason)
        self.reason = reason
        self.snapshot = snapshot
        self.stage = stage


class MotorMappingStageError(RuntimeError):
    """Motor-mapping discovery/load failed; no profile exists, no goal phase."""

    def __init__(self, reason, snapshot, stage, keeper=None):
        super().__init__(reason)
        self.reason = reason
        self.snapshot = snapshot
        self.stage = stage
        self.keeper = keeper
        self.input_frames = None      # filled by the caller when saved
        self.events_journal = None


def log(*parts):
    print(*parts, flush=True)


def fail(code, message):
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(code)


def mneed(mapping, key, context):
    if not isinstance(mapping, dict) or key not in mapping:
        raise KeyError(f"manifest missing '{key}' ({context})")
    return mapping[key]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m finger_sim.run",
        description="Virtual CAD finger: pulse closed-loop headless evaluation "
                    "or viewer (no hardware, no serial).",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true",
                      help="offline evaluation run (default when neither flag given)")
    mode.add_argument("--viewer", action="store_true",
                      help="interactive MuJoCo viewer running the same loop")
    p.add_argument("--seconds", type=float, default=None,
                   help="goal-phase duration (default 20.0); with --viewer it "
                        "also acts as an auto-exit cap for smoke runs")
    p.add_argument("--viewer-seconds", type=float, default=0.0,
                   help="viewer auto-exit cap; 0 keeps the window until closed")
    p.add_argument("--output", default=None,
                   help="headless artifact directory (default <sim>/results/demo; "
                        "relative paths resolve against cwd)")
    p.add_argument("--target-deg", nargs=4, type=float, default=None,
                   metavar=("J1", "J2", "J3", "J4"),
                   help="joint goal target in deg (default 6 -6 6 6); single "
                        "goal, closed loop, no automatic reversal")
    p.add_argument("--tcp-target", nargs=3, type=float, default=None,
                   metavar=("X", "Y", "Z"),
                   help="world TCP position target in metres (bounded "
                        "least-squares IK once, then pulse closed loop)")
    p.add_argument("--interactive", action="store_true",
                   help="read stdin commands: 'target J1 J2 J3 J4' (deg), "
                        "'stop', 'quit'")
    p.add_argument("--schedule", default=None, metavar="PATH",
                   help="JSON list of {'time_s': t, 'target_deg': [4]} or "
                        "{'time_s': t, 'stop': true}; times relative to the "
                        "goal-phase start; entries replace the current goal, "
                        "no motor command queue")
    p.add_argument("--camera-hz", type=float, default=DEFAULT_CAMERA_HZ)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--occlude", nargs=2, type=float, default=None, metavar=("T0", "T1"),
                   help="occlusion window (s, goal-relative): estimator sees "
                        "black frames; ground truth untouched "
                        "(default 0.70..0.85 of the goal phase)")
    p.add_argument("--no-occlusion", action="store_true")
    p.add_argument("--ik-tol-mm", type=float, default=2.0)
    p.add_argument("--kin-tol-mm", type=float, default=0.5,
                   help="Pinocchio-vs-MuJoCo TCP consistency tolerance")
    cal = p.add_argument_group("startup calibration")
    cal.add_argument("--calibrate", action="store_true",
                     help="run the micro-motion CalibrationSession before the "
                          "goal phase (same clock, physics never reset)")
    cal.add_argument("--reference-pose-deg", nargs=4, type=float, default=None,
                     metavar=("J1", "J2", "J3", "J4"),
                     help="declared repeatable reference joint pose in deg; "
                          "REQUIRED with --calibrate")
    cal.add_argument("--save-calibration", default=None, metavar="PATH",
                     help="where to store the fitted profile "
                          "(default <output>/calibration.json)")
    cal.add_argument("--calibration", default=None, metavar="PATH",
                     help="load a persisted mount profile for the estimator; "
                          "the camera still relocalizes from fresh pixels")
    cal.add_argument("--perturb-mounts", action="store_true",
                     help="inject deterministic simulated camera/marker mount "
                          "errors into the model (evaluation truth only)")
    cal.add_argument("--camera-offset-m", nargs=3, type=float, default=None,
                     metavar=("X", "Y", "Z"),
                     help="override the injected camera translation (m); "
                          "requires --perturb-mounts")
    cal.add_argument("--camera-rotation-deg", nargs=3, type=float, default=None,
                     metavar=("R", "P", "Y"),
                     help="override the injected camera rotation (deg); "
                          "requires --perturb-mounts")
    mapping = p.add_argument_group("motor mapping (electrical wiring discovery)")
    mapping.add_argument("--identify-motors", action="store_true",
                         help="run MotorIdentificationSession discovery on RAW "
                              "electrical channels BEFORE any mount calibration; "
                              "pixels + gyro only, no plant wiring truth")
    mapping.add_argument("--identify-only", action="store_true",
                         help="with --identify-motors: stop after the mapping "
                              "stage (no mount calibration, no goal phase)")
    mapping.add_argument("--save-motor-mapping", default=None, metavar="PATH",
                         help="where to store the identified mapping profile "
                              "(default <output>/motor_mapping.json)")
    mapping.add_argument("--motor-mapping", default=None, metavar="PATH",
                         help="load a persisted motor-mapping profile instead "
                              "of identifying; mutually exclusive with "
                              "--identify-motors")
    mapping.add_argument("--plant-channel-joints", nargs=4, type=int, default=None,
                         metavar=("C0", "C1", "C2", "C3"),
                         help="EVALUATOR-ONLY plant truth: zero-based joint "
                              "index each raw electrical channel drives, BY "
                              "CHANNEL; injected into the simulated plant "
                              "only, never passed to the identification "
                              "session (default 0 1 2 3 identity plant)")
    mapping.add_argument("--plant-direction-signs", nargs=4, type=int, default=None,
                         metavar=("S0", "S1", "S2", "S3"),
                         help="EVALUATOR-ONLY plant truth: electrical "
                              "polarity of each raw channel, BY CHANNEL "
                              "(+1/-1; default 1 1 1 1 identity plant)")
    args = p.parse_args(argv)

    if args.target_deg is not None and args.tcp_target is not None:
        p.error("--target-deg and --tcp-target are mutually exclusive")
    if args.seconds is not None and args.seconds <= 0:
        p.error("--seconds must be positive")
    if not args.viewer and args.viewer_seconds > 0:
        p.error("--viewer-seconds only makes sense with --viewer")
    if args.calibrate and args.reference_pose_deg is None:
        p.error("--calibrate requires an explicit --reference-pose-deg "
                "(the declared repeatable reference pose); refusing to "
                "assume an arbitrary pose")
    if args.calibrate and args.calibration:
        p.error("--calibrate and --calibration are mutually exclusive")
    if args.identify_only and not args.identify_motors:
        p.error("--identify-only requires --identify-motors")
    if args.identify_motors and args.motor_mapping:
        p.error("--identify-motors and --motor-mapping are mutually exclusive")
    if args.identify_motors and args.reference_pose_deg is None:
        p.error("--identify-motors requires an explicit --reference-pose-deg "
                "(the declared repeatable reference pose the probes return "
                "to); refusing to assume an arbitrary pose")
    for flag in ("camera_offset_m", "camera_rotation_deg"):
        if getattr(args, flag) is not None and not args.perturb_mounts:
            p.error(f"--{flag.replace('_', '-')} requires --perturb-mounts")
    args.plant_truth = validate_plant_truth(
        args.plant_channel_joints, args.plant_direction_signs, p)
    if args.schedule is not None:
        args.schedule_entries = load_schedule(Path(args.schedule), p)
    else:
        args.schedule_entries = []
    args.headless = args.headless or not args.viewer
    return args


def validate_plant_truth(channel_joints, channel_signs, parser):
    """CLI plant-wiring truth (evaluator-only): channel -> joint actuator.

    ``channel_joints[c]`` is the zero-based joint index that raw electrical
    channel ``c`` physically drives; ``channel_signs[c]`` is the electrical
    polarity of channel ``c`` (+1/-1).  These shape ONLY the simulated plant
    ctrl write; they are never passed to the identification session or any
    controller.  Defaults preserve the identity reference plant.
    """
    joints = ([0, 1, 2, 3] if channel_joints is None
              else [int(v) for v in channel_joints])
    signs = ([1, 1, 1, 1] if channel_signs is None
             else [int(v) for v in channel_signs])
    if sorted(joints) != [0, 1, 2, 3]:
        parser.error(f"--plant-channel-joints must be a permutation of "
                     f"0 1 2 3 (BY CHANNEL), got {joints}")
    if any(s not in (1, -1) for s in signs):
        parser.error(f"--plant-direction-signs must be four +1/-1 values "
                     f"(BY CHANNEL), got {signs}")
    return {"channel_to_joint": joints, "channel_direction_signs": signs,
            "note": ("evaluator-only hidden plant wiring; MJCF motor gear "
                     "retains the physical joint sign, the channel polarity "
                     "is injected at the ctrl write; NEVER passed to "
                     "MotorIdentificationSession or any controller")}


def load_schedule(path, parser):
    """Validate the goal-phase schedule: replace goals / stop, never queue."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"--schedule {path}: cannot read JSON ({exc})")
    if not isinstance(raw, list) or not raw:
        parser.error(f"--schedule {path}: expected a non-empty JSON list")
    entries = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or "time_s" not in item:
            parser.error(f"--schedule {path}[{i}]: missing 'time_s'")
        t_s = item["time_s"]
        if not isinstance(t_s, (int, float)) or t_s < 0:
            parser.error(f"--schedule {path}[{i}]: 'time_s' must be a number >= 0")
        if item.get("stop") is True:
            entries.append({"time_s": float(t_s), "stop": True})
        elif isinstance(item.get("target_deg"), list) and len(item["target_deg"]) == 4:
            try:
                deg = [float(v) for v in item["target_deg"]]
            except (TypeError, ValueError):
                parser.error(f"--schedule {path}[{i}]: 'target_deg' must be 4 numbers")
            entries.append({"time_s": float(t_s), "target_deg": deg})
        else:
            parser.error(f"--schedule {path}[{i}]: need 'target_deg': [4] or "
                         "'stop': true")
    entries.sort(key=lambda e: e["time_s"])
    return entries


def setup_gl(viewer_mode):
    """Headless rendering needs an offscreen GL backend; viewer uses the desktop."""
    if viewer_mode or os.environ.get("MUJOCO_GL"):
        return
    os.environ.setdefault("MUJOCO_GL", "egl")


# --------------------------------------------------------------------------
# manifest accessors
# --------------------------------------------------------------------------

def manifest_paths(manifest):
    mjcf = Path(mneed(manifest, "mjcf_path", "model outputs"))
    urdf = Path(mneed(manifest, "urdf_path", "model outputs"))
    if not mjcf.is_file():
        raise FileNotFoundError(f"MJCF not found: {mjcf}")
    return mjcf, urdf


def world_from_cad(manifest):
    return np.asarray(mneed(manifest, "world_from_cad", "frame"), dtype=float)


def manifest_tcp(manifest):
    tcp = mneed(manifest, "tcp", "TCP definition")
    return (tcp.get("site_name", "tip_tcp"),
            np.asarray(mneed(tcp, "T_link4_tcp", "tcp"), dtype=float))


def manifest_imus(manifest):
    """The 4 per-joint 6-axis IMUs, from the manifest ONLY (no scene fallback).

    Each returned entry: name/joint/body/site_name, body<-sensor
    ``T_body_sensor``, flat ``gyro_noise_std_rad_s`` / ``accel_noise_std_m_s2``
    and MuJoCo ``sensor_names`` {gyro, accel}.  The ``imu_j4`` tip entry keeps
    the historical micro-motion calibration semantics; on the real rig the
    PCA/TCA9548A channel -> joint assignment is UNKNOWN until identified --
    imu_jN names are simulation labels, not calibrated hardware facts.
    """
    imus = mneed(manifest, "imus", "IMU definitions")
    if not isinstance(imus, list) or len(imus) != 4:
        fail(EXIT_MODEL, f"{EXIT_MODEL}: manifest['imus'] must list exactly 4 "
                         "per-joint IMUs (imu_j1..imu_j4)")
    out = []
    for k, imu in enumerate(imus):
        if not isinstance(imu, dict):
            fail(EXIT_MODEL, f"{EXIT_MODEL}: manifest['imus'][{k}] is not an object")
        name = str(imu.get("name"))
        names = imu.get("sensor_names") or {}
        for key in ("joint", "body", "site_name", "T_body_sensor",
                    "gyro_noise_std_rad_s", "accel_noise_std_m_s2"):
            if key not in imu:
                fail(EXIT_MODEL, f"{EXIT_MODEL}: manifest['imus'][{k}] ({name}) "
                                 f"is missing '{key}'")
        for key in ("gyro", "accel"):
            if not names.get(key):
                fail(EXIT_MODEL, f"{EXIT_MODEL}: manifest['imus'][{k}] ({name}) "
                                 "is missing sensor_names['" + key + "']")
        T = np.asarray(imu["T_body_sensor"], dtype=float)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            fail(EXIT_MODEL, f"{EXIT_MODEL}: manifest['imus'][{k}] ({name}) "
                             "T_body_sensor must be a finite 4x4")
        out.append({
            "name": name,
            "joint": str(imu["joint"]),
            "body": str(imu["body"]),
            "site_name": str(imu["site_name"]),
            "T_body_sensor": T,
            "gyro_sensor": str(names["gyro"]),
            "accel_sensor": str(names["accel"]),
            "gyro_std_rad_s": float(imu["gyro_noise_std_rad_s"]),
            "accel_std_m_s2": float(imu["accel_noise_std_m_s2"]),
        })
    got = [e["name"] for e in out]
    if sorted(got) != ["imu_j1", "imu_j2", "imu_j3", "imu_j4"]:
        fail(EXIT_MODEL, f"{EXIT_MODEL}: manifest['imus'] must be named "
                         f"imu_j1..imu_j4, got {got}")
    return out


def imu_sensor_channels(model, imus):
    """Resolve every IMU's MuJoCo gyro/accel sensor channels; fail fast."""
    import mujoco

    channels = {}
    for imu in imus:
        ch = {}
        for key in ("gyro_sensor", "accel_sensor"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, imu[key])
            if sid < 0:
                fail(EXIT_MODEL, f"{EXIT_MODEL}: MJCF has no sensor '{imu[key]}' "
                                 f"(IMU {imu['name']}; model/manifest contract "
                                 "violated)")
            ch[key] = (sid, int(model.sensor_adr[sid]), int(model.sensor_dim[sid]))
        channels[imu["name"]] = ch
    return channels


def noisy_imu_packets(data, imus, imu_channels, rng, t_s):
    """Per-IMU measurement packets: real MuJoCo sensordata + seeded noise.

    The ONLY measurement path in the runner: each packet reads that IMU's
    own gyro/accel sensor channels; qpos/qvel/site poses never enter the
    packets.  Timestamps are the simulation sample time ``t_s`` -- the same
    clock the controller, sessions and estimator run on -- so a stale or
    replayed packet is detectable downstream instead of polluting state.
    """
    packets = {}
    for imu in imus:
        ch = imu_channels[imu["name"]]
        adr_g, dim_g = ch["gyro_sensor"][1:]
        adr_a, dim_a = ch["accel_sensor"][1:]
        gyro = np.asarray(data.sensordata[adr_g:adr_g + dim_g], dtype=float).copy()
        accel = np.asarray(data.sensordata[adr_a:adr_a + dim_a], dtype=float).copy()
        packets[imu["name"]] = {
            "gyro_sensor_rad_s":
                gyro + rng.normal(0.0, imu["gyro_std_rad_s"], gyro.shape[0]),
            "accel_sensor_m_s2":
                accel + rng.normal(0.0, imu["accel_std_m_s2"], accel.shape[0]),
            "timestamp_s": float(t_s),
        }
    return packets


def manifest_camera(manifest):
    cam = mneed(manifest, "camera", "camera definition")
    return {
        "name": cam.get("name", "phone_oblique"),
        "width": int(mneed(cam, "width", "camera")),
        "height": int(mneed(cam, "height", "camera")),
        "K": np.asarray(cam.get("K", np.eye(3)), dtype=float),
        "world_from_camera_cv": np.asarray(
            mneed(cam, "world_from_camera_cv", "camera"), dtype=float),
    }


def pulse_config(scene):
    cfg = scene.get("pulse_control")
    if not isinstance(cfg, dict):
        fail(EXIT_MODEL, f"{EXIT_MODEL}: scene_config.json has no "
                         "'pulse_control' block -- pulse closed loop needs "
                         "controller configuration")
    return cfg


def drive_torque_of(scene):
    ref = scene.get("reference_dynamics") or {}
    tau = ref.get("drive_torque_Nm")
    if tau is None:
        fail(EXIT_MODEL, f"{EXIT_MODEL}: scene_config.json reference_dynamics "
                         "has no 'drive_torque_Nm' -- motor-actuator plant "
                         "needs the fixed reference torque")
    tau = np.asarray(tau, dtype=float)
    if tau.shape != (4,) or np.any(tau <= 0):
        fail(EXIT_MODEL, f"{EXIT_MODEL}: drive_torque_Nm must be 4 positive "
                         f"torques, got {tau.tolist()}")
    return tau


# --------------------------------------------------------------------------
# model preparation + validation
# --------------------------------------------------------------------------

def resolve_objects(model, manifest, scene):
    import mujoco

    info = {"joints": []}
    actuators, qpos_adr = [], []
    for joint in mneed(manifest, "joints", "joints"):
        name = mneed(joint, "name", "joint")
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            fail(EXIT_MODEL, f"{EXIT_MODEL}: MJCF has no joint '{name}' "
                             "(model/manifest contract violated)")
        aid = -1
        for a in range(model.nu):
            if (model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                    and int(model.actuator_trnid[a, 0]) == jid):
                aid = a
                break
        if aid < 0:
            fail(EXIT_MODEL, f"{EXIT_MODEL}: no actuator drives joint '{name}'")
        info["joints"].append(name)
        actuators.append(aid)
        qpos_adr.append(int(model.jnt_qposadr[jid]))
    info["actuators"] = np.asarray(actuators, dtype=int)
    info["qpos_adr"] = np.asarray(qpos_adr, dtype=int)

    imus = manifest_imus(manifest)
    info["imus"] = imus
    info["imu_sensors"] = imu_sensor_channels(model, imus)

    tcp_site, T_link4_tcp = manifest_tcp(manifest)
    info["tcp_site_name"] = tcp_site
    info["tcp_site_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_site)
    if info["tcp_site_id"] < 0:
        fail(EXIT_MODEL, f"{EXIT_MODEL}: MJCF has no site '{tcp_site}' for TCP "
                         "ground truth")
    info["T_link4_tcp"] = T_link4_tcp

    cam = manifest_camera(manifest)
    info["camera"] = cam
    info["camera_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA,
                                          cam["name"])
    if info["camera_id"] < 0:
        log(f"[run] note: MJCF has no camera '{cam['name']}'; rendering from "
            "manifest camera pose via a posed free camera.")
    return info


def true_tcp_world(data, info, model):
    """Evaluator-only ground-truth TCP from the MuJoCo tip_tcp site."""
    return np.asarray(data.site_xpos[info["tcp_site_id"]], dtype=float).copy()


def kinematics_crosscheck(model, data, manifest, info, kin, tol_mm=0.5, n_samples=8):
    """Pinocchio/URDF TCP vs the actual MuJoCo tip_tcp site. Evaluator-only."""
    import mujoco

    ranges_rad = _control.joint_ranges_rad(manifest)
    rng = np.random.default_rng(DEFAULT_SEED + 2)
    samples = []

    def err_mm(q):
        data.qpos[info["qpos_adr"]] = q
        mujoco.mj_forward(model, data)
        p_mj = true_tcp_world(data, info, model)
        p_pin = np.asarray(kin.tcp_pose(q), dtype=float)[:3, 3]
        return float(np.linalg.norm(p_mj - p_pin) * 1e3)

    zero = err_mm(np.zeros(4))
    worst = zero
    for _ in range(n_samples):
        q = rng.uniform(ranges_rad[:, 0], ranges_rad[:, 1])
        e = err_mm(q)
        samples.append({"q_rad": q.tolist(), "err_mm": e})
        worst = max(worst, e)
    data.qpos[info["qpos_adr"]] = 0.0
    mujoco.mj_forward(model, data)
    return {
        "method": "Pinocchio(URDF) tcp_pose vs MuJoCo tip_tcp site",
        "tol_mm": float(tol_mm),
        "zero_pose_err_mm": zero,
        "max_err_mm": worst,
        "samples": samples,
        "pass": bool(worst <= tol_mm),
    }


def urdf_check(urdf_path):
    """URDF must at least be loadable; report details instead of crashing early."""
    result = {"path": str(urdf_path), "xml_ok": False, "mujoco_loadable": False,
              "joints": [], "error": None}
    try:
        import xml.etree.ElementTree as ET
        root = ET.parse(urdf_path).getroot()
        result["xml_ok"] = True
        result["joints"] = [j.get("name") for j in root.findall("joint")]
    except Exception as exc:
        result["error"] = f"XML parse failed: {exc}"
        return result
    try:
        import mujoco
        mujoco.MjModel.from_xml_path(str(urdf_path))
        result["mujoco_loadable"] = True
    except Exception as exc:
        result["error"] = f"MuJoCo URDF import failed: {exc}"
    return result


# --------------------------------------------------------------------------
# goal target resolution
# --------------------------------------------------------------------------

def validate_target_rad(q_rad, ranges_rad):
    q = np.asarray(q_rad, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise TargetRejected(f"joint target must be 4 finite numbers, got "
                             f"{np.asarray(q_rad).tolist()}")
    lo, hi = ranges_rad[:, 0], ranges_rad[:, 1]
    if np.any(q < lo) or np.any(q > hi):
        raise TargetRejected(
            f"joint target {np.round(np.rad2deg(q), 3).tolist()} deg is outside "
            f"software bounds {np.round(np.rad2deg(lo), 3).tolist()}.."
            f"{np.round(np.rad2deg(hi), 3).tolist()} deg; refusing to clamp")


def resolve_initial_target(args, manifest, kin):
    """CLI goal -> joint target. TCP goals go through PositionIK exactly once."""
    ranges_rad = _control.joint_ranges_rad(manifest)
    info = {"source": None, "target_deg": None, "tcp_ik": None}
    if args.tcp_target is not None:
        ik = PositionIK(manifest, kin, tol_m=args.ik_tol_mm * 1e-3)
        res = ik.solve(np.zeros(4), np.asarray(args.tcp_target, dtype=float))
        info["tcp_ik"] = {
            "target_m": list(args.tcp_target), "converged": bool(res.converged),
            "iterations": res.iterations, "position_error_m": res.position_error_m,
            "message": res.message, "q_rad": np.asarray(res.q_rad, float).tolist(),
        }
        if not res.converged:
            fail(EXIT_IK,
                 f"{EXIT_IK}: TCP target {args.tcp_target} m is not reachable: "
                 f"{res.message}. Closest joint solution (deg) "
                 f"{np.round(np.rad2deg(res.q_rad), 2).tolist()} -- refusing to "
                 "fake success.")
        q_rad = np.asarray(res.q_rad, dtype=float)
        info["source"] = "tcp_ik"
    else:
        deg = (np.asarray(args.target_deg, dtype=float) if args.target_deg is not None
               else np.asarray(DEFAULT_TARGET_DEG, dtype=float))
        q_rad = np.deg2rad(deg)
        info["source"] = "joint_deg"
    try:
        validate_target_rad(q_rad, ranges_rad)
    except TargetRejected as exc:
        fail(EXIT_INVALID_TARGET, f"{EXIT_INVALID_TARGET}: initial goal "
                                  f"rejected: {exc}")
    info["target_deg"] = np.rad2deg(q_rad).tolist()
    return q_rad, info


# --------------------------------------------------------------------------
# rendering helpers
# --------------------------------------------------------------------------

def annotate(img_bgr, detections):
    """Draw detected marker corners + ids (pixels only, no ground truth)."""
    import cv2

    out = img_bgr.copy()
    for mid, corners in sorted((detections or {}).items()):
        pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        cv2.polylines(out, [pts.astype(np.int32).reshape(-1, 1, 2)], True,
                      (0, 255, 0), 2)
        c = pts.mean(axis=0).astype(int)
        cv2.putText(out, f"id{mid}", (int(c[0]) - 12, int(c[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


class FrameKeeper:
    """Holds first / closest-to-mid / last rendered frames for PNG export."""

    def __init__(self, mid_target_s):
        self.mid_target = mid_target_s
        self.frames = {"first": None, "mid": None, "last": None}

    def update(self, t_s, img_bgr, detections):
        if self.frames["first"] is None:
            self.frames["first"] = (t_s, img_bgr, detections)
        if (self.frames["mid"] is None
                or abs(t_s - self.mid_target)
                < abs(self.frames["mid"][0] - self.mid_target)):
            self.frames["mid"] = (t_s, img_bgr, detections)
        self.frames["last"] = (t_s, img_bgr, detections)

    def save(self, out_dir):
        import cv2

        paths = {}
        for tag, frame in self.frames.items():
            if frame is None:
                continue
            t_s, img, det = frame
            path = out_dir / f"frame_{tag}.png"
            cv2.imwrite(str(path), annotate(img, det))
            paths[tag] = {"path": str(path), "t_s": t_s, "n_detected": len(det or {})}
        return paths


class RMSEAcc:
    def __init__(self, dim):
        self.n = 0
        self.sumsq = np.zeros(dim)

    def add(self, values):
        self.n += 1
        self.sumsq += np.asarray(values, dtype=float) ** 2

    def rmse(self):
        if not self.n:
            return None
        return np.sqrt(self.sumsq / self.n).tolist()


# --------------------------------------------------------------------------
# shared closed-loop engine (headless and viewer use exactly this code)
# --------------------------------------------------------------------------

class PulseEngine:
    """Physics stepping + estimator feeding around one PulseController.

    Everything runs on the absolute MuJoCo ``data.time`` clock: controller
    ticks, Observation timestamps and scheduler deadlines are all the same
    time base, so a calibration stage before the goal phase can never produce
    observations stamped after the controller's now.
    """

    def __init__(self, manifest, scene, model, data, mj, obj_info, args,
                 estimator, rng, mapping, plant):
        self.manifest, self.scene, self.model, self.data, self.mj = \
            manifest, scene, model, data, mj
        self.obj_info = obj_info
        self.actuators = obj_info["actuators"]
        self.ranges_rad = _control.joint_ranges_rad(manifest)
        self.controller = PulseController(manifest, pulse_config(scene))
        self.drive_torque = drive_torque_of(scene)
        self.mapping = mapping
        self.plant = plant
        self.estimator = estimator
        self.camera = manifest_camera(manifest)
        self.imus = manifest_imus(manifest)
        self.rng = rng
        self.physics_dt = float(model.opt.timestep)
        self.camera_dt = 1.0 / args.camera_hz
        self.pending = None          # newest Observation, handed to next tick
        self.pulse_watch = {"active": None, "started_abs_s": None, "on_time_s": 0.0}
        self.pulse_stats = {"started": 0, "total_on_time_s": 0.0,
                            "durations_s": [], "max_on_time_s": 0.0,
                            "durations_note": "durations_s are requested; on-time totals integrate actual driven physics steps"}
        self.event_cursor = {"controller": 0, "scheduler": 0}
        self.events = []             # every drained controller/scheduler event
        self.stop_requests = []      # runner-issued stop calls
        self.target_history = []
        self.last_target_rad = None

    # -- control plane ----------------------------------------------------

    def command_target(self, q_rad, now_abs_s, source):
        """Set/replace the goal; explicit rejection, never silent clamping."""
        try:
            validate_target_rad(q_rad, self.ranges_rad)
            self.controller.set_target(np.asarray(q_rad, dtype=float), now_abs_s)
        except (ValueError, TypeError) as exc:
            entry = {"time_abs_s": round(float(now_abs_s), 6), "source": source,
                     "target_deg": (np.rad2deg(np.asarray(q_rad, float))
                                    .tolist() if q_rad is not None else None),
                     "accepted": False, "reason": str(exc)}
            self.target_history.append(entry)
            log(f"[goal] REJECTED {source}: {exc}")
            return False
        self.last_target_rad = np.asarray(q_rad, dtype=float).copy()
        entry = {"time_abs_s": round(float(now_abs_s), 6), "source": source,
                 "target_deg": np.rad2deg(self.last_target_rad).tolist(),
                 "accepted": True}
        self.target_history.append(entry)
        log(f"[goal] target set ({source}) J1..J4 = "
            f"{np.round(entry['target_deg'], 3).tolist()} deg at t={now_abs_s:.3f} s")
        return True

    def request_stop(self, now_abs_s, reason):
        self.controller.stop(now_abs_s, reason=reason)
        self.stop_requests.append({"time_abs_s": round(float(now_abs_s), 6),
                                   "reason": reason})
        log(f"[goal] stop requested ({reason}) at t={now_abs_s:.3f} s")

    def physics_step(self):
        """One physics tick: controller tick, ctrl write, mj_step.

        The controller emits LOGICAL-slot electrical-signed drives (learned
        ``pulse_control.direction_signs`` applied exactly once inside the
        controller); ``route_joint_drives`` only permutes them to raw
        electrical channels, and the hidden plant truth maps channel ->
        actuator.  Identity mapping + identity plant == legacy behavior.
        """
        t = self.data.time
        self.controller.tick(t, self.pending)
        self.pending = None
        self._watch_pulses(t)
        write_plant_ctrl(self.data, self.actuators,
                         self.mapping.route_joint_drives(
                             self.controller.scheduler.directions),
                         self.plant, self.drive_torque)
        self.mj.mj_step(self.model, self.data)
        if self.pulse_watch["active"] is not None:
            actual_step_s = float(self.data.time) - t
            self.pulse_watch["on_time_s"] += actual_step_s
            self.pulse_stats["total_on_time_s"] += actual_step_s
            self.pulse_stats["max_on_time_s"] = max(
                self.pulse_stats["max_on_time_s"], self.pulse_watch["on_time_s"])

    def _watch_pulses(self, t):
        """Runner-side pulse accounting (counts/on-time for the report)."""
        active = self.controller.scheduler.active
        if (active is not None and (self.pulse_watch["active"] is None
                or active.command_id != self.pulse_watch["active"].command_id)):
            dur = float(active.duration_s)
            self.pulse_stats["started"] += 1
            self.pulse_stats["durations_s"].append(dur)
            self.pulse_watch = {"active": active, "started_abs_s": t, "on_time_s": 0.0}
        elif active is None and self.pulse_watch["active"] is not None:
            self.pulse_watch = {"active": None, "started_abs_s": None, "on_time_s": 0.0}

    # -- estimator plane ---------------------------------------------------

    def capture(self, renderer, t_s, occluded):
        """Render, sense, estimate; queue the Observation for the next tick.

        The estimator packet is the ONLY thing the controller ever learns
        about the plant; it is stamped with the same absolute clock and fed
        exactly once, always with timestamp <= the consuming tick's now.
        """
        renderer.update_scene(self.data, camera=self.camera["name"])
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        img_est = np.zeros_like(img) if occluded else img

        packets = noisy_imu_packets(self.data, self.imus,
                                    self.obj_info["imu_sensors"], self.rng, t_s)
        result = self.estimator.update(img_est, packets, t_s)
        self.pending = Observation(
            q_rad=np.asarray(result["q_rad"], dtype=float),
            qdot_rad_s=np.asarray(result["qdot_rad_s"], dtype=float),
            timestamp_s=float(t_s),
            status=str(result.get("status")),
            camera_calibrated=bool(result.get("camera_calibrated")),
            obs_rank=(None if result.get("obs_rank") is None
                      else int(result["obs_rank"])),
        )
        detections = est.detect_markers(img_est)
        return {
            "t_s": float(t_s), "occluded": bool(occluded), "result": result,
            "img_est": img_est, "detections": detections,
        }

    # -- events -------------------------------------------------------------

    def drain_events(self):
        new = []
        for source_name in ("controller", "scheduler"):
            source = (self.controller if source_name == "controller"
                      else self.controller.scheduler)
            events = getattr(source, "events", None) or []
            cursor = self.event_cursor[source_name]
            while cursor < len(events):
                ev = events[cursor]
                record = dict(ev) if isinstance(ev, dict) else {"event": ev}
                record.setdefault("source", source_name)
                record.setdefault("time_abs_s",
                                  round(float(self.data.time), 6))
                if "motor" in record:
                    # Scheduler motors stay in LOGICAL joint slots for
                    # control/calibration; append the raw electrical channel
                    # (one-based ESP M = channel + 1) for unambiguous logs.
                    record.setdefault("index_space", "logical_joint")
                    ch = int(self.mapping.joint_to_channel[int(record["motor"])])
                    record.setdefault("electrical_channel", ch)
                    record.setdefault("esp_channel_one_based", ch + 1)
                new.append(record)
                cursor += 1
            self.event_cursor[source_name] = cursor
        self.events.extend(new)
        return new

    # -- trace snapshot -----------------------------------------------------

    def trace_snapshot(self):
        ctrl = self.controller
        err = ctrl.error_rad
        active = ctrl.scheduler.active
        remaining = None
        pulse_motor = pulse_dir = ""
        if active is not None and self.pulse_watch["started_abs_s"] is not None:
            try:
                remaining = max(0.0, float(
                    ctrl.scheduler.remaining_s(float(self.data.time))))
            except (AttributeError, TypeError):
                remaining = max(0.0, float(active.duration_s)
                                - (float(self.data.time)
                                   - self.pulse_watch["started_abs_s"]))
            pulse_motor, pulse_dir = int(active.motor), int(active.direction)
        return {
            "state": str(ctrl.state),
            "err_rad": (None if err is None else np.asarray(err, dtype=float)),
            "directions": np.asarray(ctrl.scheduler.directions, dtype=float),
            "pulse_motor": pulse_motor, "pulse_dir": pulse_dir,
            "pulse_remaining_s": remaining,
        }


def goal_outcome(engine, quit_requested):
    """Map the final controller state to an honest run outcome.

    Duration elapsing is never success by itself: unfinished/timeout are
    distinct unreached outcomes, explicit stops are successful stops.
    """
    state_str = str(engine.controller.state or "").lower()
    if quit_requested:
        return "stopped", "quit command"
    if "timeout" in state_str or any(
            "timeout" in json.dumps(ev, default=str).lower()
            for ev in engine.events):
        return "timeout", f"controller state '{engine.controller.state}'"
    if "converged" in state_str:
        return "converged", f"controller state '{engine.controller.state}'"
    if engine.stop_requests:
        return "stopped", ("explicit stop: "
                           + ", ".join(r["reason"] for r in engine.stop_requests))
    if engine.last_target_rad is None:
        return "unfinished", "no goal was ever accepted"
    return "unfinished", "goal phase duration elapsed without convergence"


OUTCOME_EXIT = {"converged": EXIT_OK, "stopped": EXIT_OK,
                "timeout": EXIT_UNREACHED, "unfinished": EXIT_UNREACHED}


def process_inputs(engine, cmd_queue, schedule, schedule_idx, goal_start_abs,
                   state):
    """Interactive stdin + JSON schedule; both replace the goal, never queue."""
    now_abs = engine.data.time
    if cmd_queue is not None:
        while True:
            try:
                item = cmd_queue.get_nowait()
            except queue.Empty:
                break
            if item is None:            # stdin EOF: stop feeding, keep running
                state["stdin_open"] = False
                continue
            handle_stdin_line(engine, item, now_abs, state)
    while schedule_idx < len(schedule):
        entry = schedule[schedule_idx]
        if now_abs - goal_start_abs + 1e-9 < entry["time_s"]:
            break
        if entry.get("stop"):
            engine.request_stop(now_abs, reason="schedule_stop")
        else:
            engine.command_target(np.deg2rad(np.asarray(entry["target_deg"])),
                                  now_abs, source=f"schedule@{entry['time_s']:g}s")
        schedule_idx += 1
    return schedule_idx


def handle_stdin_line(engine, line, now_abs, state):
    try:
        parts = shlex.split(line)
    except ValueError as exc:
        log(f"[stdin] ignored ({exc}): {line!r}")
        return
    if not parts:
        return
    verb = parts[0].lower()
    if verb == "stop":
        engine.request_stop(now_abs, reason="user_stop")
    elif verb == "quit":
        state["quit"] = True
    elif verb == "target" and len(parts) == 5:
        try:
            deg = [float(v) for v in parts[1:5]]
        except ValueError:
            log(f"[stdin] ignored: 'target' needs 4 numbers, got {parts[1:]}")
            return
        engine.command_target(np.deg2rad(np.asarray(deg)), now_abs,
                              source="stdin")
    else:
        log(f"[stdin] ignored: unknown command {line!r} "
            "(expected 'target J1 J2 J3 J4', 'stop', 'quit')")


def spawn_stdin_reader(cmd_queue):
    def reader():
        for line in sys.stdin:
            line = line.strip()
            if line:
                cmd_queue.put(line)
        cmd_queue.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    return thread


def print_events(events):
    for ev in events:
        log(f"[{'ctrl' if ev.get('source') == 'controller' else 'sched'}] "
            f"{json.dumps(ev, default=str)}")


# --------------------------------------------------------------------------
# motor mapping: plant write + routing + event annotation
# --------------------------------------------------------------------------

def write_plant_ctrl(data, actuators, channel_drives, plant, drive_torque):
    """Write RAW electrical channel drives into the MJCF actuator slots.

    ``channel_drives[c]`` is the electrical-signed command on raw channel
    ``c`` (already sign-multiplied upstream: controller/calibration in
    LOGICAL slots via ``pulse_control.direction_signs``, discovery directly
    on channels).  The hidden plant truth maps channel -> joint actuator
    (``channel_to_joint``) and injects the channel polarity; the MJCF motor
    gear retains the physical joint sign.  With the identity plant and the
    identity mapping this is exactly ``ctrl[actuators] = directions *
    drive_torque`` (legacy behavior).
    """
    c2j = plant["channel_to_joint"]
    csign = plant["channel_direction_signs"]
    for c in range(4):
        j = int(c2j[c])
        data.ctrl[actuators[j]] = (float(channel_drives[c])
                                   * float(csign[c]) * float(drive_torque[j]))


def annotate_motor_events(events, index_space, joint_to_channel=None):
    """Tag motor indices so command logs cannot be misread across mappings.

    ``index_space`` is ``'logical_joint'`` (controller/calibration scheduler
    slots, J1..J4 zero-based) or ``'electrical_channel_zero_based'``
    (discovery scheduler).  The zero-based raw ``electrical_channel`` and
    the one-based ``esp_channel_one_based`` (ESP M = channel + 1) are
    appended so users can never mistake a command's motor slot for the wire
    channel after a permutation.  Mutates dicts in place.
    """
    for ev in events or []:
        if not isinstance(ev, dict) or "motor" not in ev:
            continue
        m = int(ev["motor"])
        ev["index_space"] = index_space
        if index_space == "logical_joint" and joint_to_channel is not None:
            ch = int(joint_to_channel[m])
        else:
            ch = m
        ev["electrical_channel"] = ch
        ev["esp_channel_one_based"] = ch + 1
    return events


def mapping_truth_agreement(mapping, plant):
    """Independent evaluator-only comparison vs the injected plant wiring.

    Truth: channel ``c`` drives joint ``channel_to_joint[c]`` and +1
    electrical on channel ``c`` moves that joint by
    ``channel_direction_signs[c]``.  The inferred mapping agrees when
    ``joint_to_channel`` inverts the truth permutation and the learned
    logical signs equal the channel polarity seen through it.  This truth
    NEVER entered the identification session; it is report-only evidence.
    """
    c2j = [int(v) for v in plant["channel_to_joint"]]
    csign = [int(v) for v in plant["channel_direction_signs"]]
    truth_j2c = [0] * 4
    for c, j in enumerate(c2j):
        truth_j2c[j] = c
    truth_signs = [csign[truth_j2c[j]] for j in range(4)]
    inferred_j2c = [int(v) for v in mapping.joint_to_channel]
    inferred_signs = [int(v) for v in mapping.direction_signs]
    return {
        "agrees": bool(inferred_j2c == truth_j2c and inferred_signs == truth_signs),
        "permutation_agrees": bool(inferred_j2c == truth_j2c),
        "signs_agree": bool(inferred_signs == truth_signs),
        "truth_joint_to_channel": truth_j2c,
        "truth_direction_signs_logical": truth_signs,
        "inferred_joint_to_channel": inferred_j2c,
        "inferred_direction_signs_logical": inferred_signs,
        "note": ("independent evaluator comparison against --plant-* truth; "
                 "the identification session never saw these values"),
    }


def calibration_watchdog_s(scene):
    cal = scene.get("calibration") or {}
    stationary = float(cal.get("stationary_s", 0.3))
    pulse_s = float(cal.get("pulse_s", 0.012))
    settle = float(cal.get("settle_s", 0.12))
    pulse_count = int(cal.get("pulse_count", 3))
    # Four direction groups per joint, settling after every individual pulse.
    return stationary + 4 * 4 * pulse_count * (pulse_s + settle) + 5.0


def run_calibration_stage(args, manifest, scene, model, data, mj, obj_info,
                          rng, renderer, mapping, plant, on_frame=None):
    """Bounded micro-motion identification stage on the shared clock.

    Controls ONLY the session's probe pulses; no goal controller exists yet.
    ``scene`` must already carry the learned ``pulse_control.direction_signs``
    (``mapping.apply_scene``); the session multiplies them once in LOGICAL
    joint slots and the runner routes the result through
    ``mapping.route_joint_drives`` (permutation only) into the plant's
    channel->actuator truth.  Ctrl is zeroed in finally even on failure.
    Never touches qpos.
    """
    ref_deg = np.asarray(args.reference_pose_deg, dtype=float)
    direction_signs = np.asarray(pulse_config(scene)["direction_signs"],
                                 dtype=float)
    session = CalibrationSession(manifest, scene, np.deg2rad(ref_deg),
                                 direction_signs)
    drive_torque = drive_torque_of(scene)
    camera = manifest_camera(manifest)
    camera_dt = 1.0 / args.camera_hz
    imus = manifest_imus(manifest)
    stage = {"start_abs_s": None, "end_abs_s": None, "frames": 0,
             "watchdog_cap_s": None, "reference_pose_deg": ref_deg.tolist()}
    cap_s = calibration_watchdog_s(scene)
    stage["watchdog_cap_s"] = cap_s
    # Evaluator-only safety truth (parent requirement): independent check that
    # the micro-motion really stayed tiny and contact-free.  Recorded for the
    # report, NEVER passed to CalibrationSession or any controller.
    cal_cfg = scene.get("calibration") or {}
    max_excursion_deg = float(cal_cfg.get("max_excursion_deg", 1.5))
    max_on_time_budget_s = float(cal_cfg.get("max_on_time_per_joint_s", 0.18))
    truth = {
        "q_start_rad": None,
        "max_excursion_rad": np.zeros(4),
        "max_contacts": 0,
        "pulse_max_on_time_s": 0.0,
        "per_joint_on_time_s": [0.0] * 4,
        "_on_run_s": [0.0] * 4,
    }
    try:
        mj.mj_forward(model, data)
        t0 = float(data.time)
        stage["start_abs_s"] = t0
        truth["q_start_rad"] = data.qpos[obj_info["qpos_adr"]].copy()
        renderer.update_scene(data, camera=camera["name"])
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        session.observe_image(img, t0)
        stage["frames"] += 1
        next_cam_t = t0 + camera_dt
        while not session.done and session.failed_reason is None:
            t = float(data.time)
            session.observe_imu(
                noisy_imu_packets(data, imus, obj_info["imu_sensors"], rng, t), t)
            session.tick(t)
            write_plant_ctrl(data, obj_info["actuators"],
                             mapping.route_joint_drives(
                                 session.scheduler.directions),
                             plant, drive_torque)
            driving = np.abs(data.ctrl[obj_info["actuators"]]) > 0
            mj.mj_step(model, data)
            # evaluator truth sampling (report only)
            rel = np.abs(data.qpos[obj_info["qpos_adr"]]
                         - truth["q_start_rad"])
            truth["max_excursion_rad"] = np.maximum(truth["max_excursion_rad"],
                                                    rel)
            truth["max_contacts"] = max(truth["max_contacts"], int(data.ncon))
            actual_step_s = float(data.time) - t
            for motor, on in enumerate(driving):
                if on:
                    truth["per_joint_on_time_s"][motor] += actual_step_s
                    truth["_on_run_s"][motor] += actual_step_s
                else:
                    truth["_on_run_s"][motor] = 0.0
            truth["pulse_max_on_time_s"] = max(
                truth["pulse_max_on_time_s"], max(truth["_on_run_s"]))
            if data.time + 1e-9 >= next_cam_t:
                renderer.update_scene(data, camera=camera["name"])
                img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                session.observe_image(img, float(data.time))
                stage["frames"] += 1
                next_cam_t += camera_dt
                if on_frame is not None:
                    on_frame()
            if float(data.time) - t0 > cap_s:
                break
    finally:
        data.ctrl[:] = 0.0
    stage["end_abs_s"] = float(data.time)
    excursion_deg = np.rad2deg(truth.pop("max_excursion_rad"))
    truth.pop("_on_run_s")
    truth["max_excursion_deg"] = np.round(excursion_deg, 4).tolist()
    truth["q_start_rad"] = (truth["q_start_rad"].tolist()
                            if truth["q_start_rad"] is not None else None)
    # holdout check: how far the true prepared pose sits from the DECLARED
    # reference (profile carries reference_verified=false; this is the
    # evaluator-side cross-check, never fed back to session/estimator)
    truth["declared_reference_deg"] = ref_deg.tolist()
    truth["q_start_minus_declared_ref_deg"] = np.round(
        np.rad2deg(np.asarray(truth["q_start_rad"]) - np.deg2rad(ref_deg)),
        4).tolist()
    truth["excursion_within_cap"] = bool(
        np.all(excursion_deg <= max_excursion_deg))
    truth["excursion_cap_deg"] = max_excursion_deg
    truth["on_time_within_budget"] = bool(
        all(t <= max_on_time_budget_s + 1e-12
            for t in truth["per_joint_on_time_s"]))
    truth["per_joint_on_time_budget_s"] = max_on_time_budget_s
    truth["contact_free"] = bool(truth["max_contacts"] == 0)
    truth["note"] = ("evaluator-only independent truth (MuJoCo qpos/contact "
                     "counts); never fed to CalibrationSession or controller")
    stage["safety_truth"] = truth

    if session.failed_reason is not None:
        raise CalibrationStageError(str(session.failed_reason),
                                    session.snapshot(), stage)
    if not session.done:
        raise CalibrationStageError(
            f"calibration stage watchdog: no result within {cap_s:.2f} s of "
            "physics time", session.snapshot(), stage)
    try:
        profile = session.result()
    except RuntimeError as exc:
        raise CalibrationStageError(str(exc), session.snapshot(), stage) from exc
    return profile, session, stage


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def estimator_from_profile(manifest, profile):
    """Calibrated estimator; its camera comes from THIS session's fit only.

    PoseEstimator(calibration=profile) applies the fitted marker mounts to a
    copy of the NOMINAL manifest itself -- never pass it a pre-calibrated
    manifest or the mounts would be composed twice.
    """
    estimator = est.PoseEstimator(manifest, use_imu=True, calibration=profile)
    estimator.set_camera_calibration(profile["session_camera_from_world"],
                                     source="micro_calibration")
    return estimator


def save_profile(profile, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(profile, fh, indent=2, default=_json_default)


# --------------------------------------------------------------------------
# motor mapping stage (Runner integration of MotorIdentificationSession)
# --------------------------------------------------------------------------

def run_motor_identification_stage(args, manifest, scene, model, data, mj,
                                   obj_info, rng, renderer, plant,
                                   on_frame=None, poll_control=None):
    """Discovery of the channel->joint wiring on RAW electrical channels.

    The session sees rendered pixels + noisy sensor-frame gyro only, stamped
    with the same absolute ``data.time`` clock; its PulseScheduler works in
    RAW electrical channel slots and BYPASSES any saved/manual mapping.  The
    hidden ``--plant-*`` truth shapes only the ctrl write.  Stop/quit/
    viewer-close are polled EVERY physics step and abort the session
    immediately (latched failure, no resume).  Physics is never reset and
    the stage returns the actual estimator input frames for the artifacts.
    """
    ref_deg = np.asarray(args.reference_pose_deg, dtype=float)
    stage = {"start_abs_s": None, "end_abs_s": None, "frames": 0,
             "watchdog_cap_s": None, "reference_pose_deg": ref_deg.tolist(),
             "index_space": "electrical_channel_zero_based",
             "stop_requests": [], "events": []}
    # Evaluator-only safety truth (report only, NEVER passed to the session):
    # per-channel driven time, joint excursion and contacts of the probes.
    truth = {
        "q_start_rad": None,
        "max_excursion_rad": np.zeros(4),
        "max_contacts": 0,
        "per_joint_on_time_s": [0.0] * 4,
        "_on_run_s": [0.0] * 4,
    }
    keeper = FrameKeeper(mid_target_s=2.0)
    event_cursor = 0
    abort_reason = None
    # Session construction validates the reference pose and the scene config;
    # a rejection is a stage failure (exit 8 + report + artifacts), never a
    # raw traceback. The original reason is retained verbatim.
    try:
        session = MotorIdentificationSession(manifest, scene,
                                             np.deg2rad(ref_deg))
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise MotorMappingStageError(
            f"identification setup rejected: {exc}", None, stage,
            keeper) from exc
    keeper.mid_target = float(session.expected_duration_s) / 2.0
    cap_s = float(session.expected_duration_s) + 5.0
    stage["watchdog_cap_s"] = cap_s
    drive_torque = drive_torque_of(scene)
    camera = manifest_camera(manifest)
    camera_dt = 1.0 / args.camera_hz
    imus = manifest_imus(manifest)
    # stdout budget for raw pulse lifecycle lines (subprocess drivers inject
    # STOP mid-pulse by reading these, not by timing guesses)
    printed_pulse_events = {"n": 0}
    sched_event_cursor = {"n": 0}

    def drain_session_events():
        nonlocal event_cursor
        # 1) identification-session semantic events (e.g.
        #    event='pulse_start'/'pulse_expired'); journal copies only.
        while event_cursor < len(session.events):
            ev = session.events[event_cursor]
            record = dict(ev) if isinstance(ev, dict) else {"event": ev}
            record.setdefault("source", "identification")
            # Logging-boundary annotation on COPIES only; the session's own
            # event list is never mutated.  Channel-keyed records get the
            # explicit index-space keys (motor/channel both = raw channel).
            if "motor" in record:
                record.setdefault("index_space",
                                  "electrical_channel_zero_based")
                ch = int(record["motor"])
                record.setdefault("electrical_channel", ch)
                record.setdefault("esp_channel_one_based", ch + 1)
            elif "channel" in record:
                record.setdefault("index_space",
                                  "electrical_channel_zero_based")
                record.setdefault("electrical_channel", int(record["channel"]))
                record.setdefault("esp_channel_one_based",
                                  int(record["channel"]) + 1)
            stage["events"].append(record)
            event_cursor += 1
        # 2) raw PulseScheduler audit: the ACTUAL start/expire/cancel dicts
        #    (real pulses, real cancels -- e.g. reason=user_stop on abort).
        #    These are the lines printed for mid-pulse STOP injection.
        sched_events = session.scheduler.events
        while sched_event_cursor["n"] < len(sched_events):
            ev = sched_events[sched_event_cursor["n"]]
            record = dict(ev) if isinstance(ev, dict) else {"event": ev}
            record.setdefault("source", "scheduler")
            if "motor" in record:
                record.setdefault("index_space",
                                  "electrical_channel_zero_based")
                ch = int(record["motor"])
                record.setdefault("electrical_channel", ch)
                record.setdefault("esp_channel_one_based", ch + 1)
            elif "channel" in record:
                record.setdefault("index_space",
                                  "electrical_channel_zero_based")
                record.setdefault("electrical_channel", int(record["channel"]))
                record.setdefault("esp_channel_one_based",
                                  int(record["channel"]) + 1)
            stage["events"].append(record)
            if (record.get("type") in ("start", "expire", "cancel")
                    and printed_pulse_events["n"] < 48):
                printed_pulse_events["n"] += 1
                log(f"[identify-pulse] {json.dumps(record, default=str)}")
            sched_event_cursor["n"] += 1

    try:
        mj.mj_forward(model, data)
        t0 = float(data.time)
        stage["start_abs_s"] = t0
        truth["q_start_rad"] = data.qpos[obj_info["qpos_adr"]].copy()
        renderer.update_scene(data, camera=camera["name"])
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        keeper.update(t0, img, None)
        session.observe_image(img, t0)
        stage["frames"] += 1
        # Stable stdout sync point for drivers: session armed, initial frame
        # consumed, no probe tick has run yet.
        log("MOTOR_IDENTIFICATION_READY")
        next_cam_t = t0 + camera_dt
        while not session.done and session.failed_reason is None:
            t = float(data.time)
            session.observe_imu(
                noisy_imu_packets(data, imus, obj_info["imu_sensors"], rng, t), t)
            session.tick(t)
            write_plant_ctrl(data, obj_info["actuators"],
                             session.scheduler.directions, plant, drive_torque)
            driving = np.abs(data.ctrl[obj_info["actuators"]]) > 0
            mj.mj_step(model, data)
            # evaluator truth sampling (report only)
            rel = np.abs(data.qpos[obj_info["qpos_adr"]] - truth["q_start_rad"])
            truth["max_excursion_rad"] = np.maximum(truth["max_excursion_rad"],
                                                    rel)
            truth["max_contacts"] = max(truth["max_contacts"], int(data.ncon))
            actual_step_s = float(data.time) - t
            for joint, on in enumerate(driving):
                if on:
                    truth["per_joint_on_time_s"][joint] += actual_step_s
                    truth["_on_run_s"][joint] += actual_step_s
                else:
                    truth["_on_run_s"][joint] = 0.0
            # cancellation is processed EVERY step, never after the stage
            if poll_control is not None:
                action = poll_control()
                if action is not None:
                    abort_reason = action
                    session.abort(float(data.time), reason=action)
                    stage["stop_requests"].append(
                        {"time_abs_s": round(float(data.time), 6),
                         "reason": action})
                    stage["events"].append({"type": "runner_abort",
                                            "source": "runner",
                                            "time_s": float(data.time),
                                            "reason": action})
            if data.time + 1e-9 >= next_cam_t:
                renderer.update_scene(data, camera=camera["name"])
                img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                keeper.update(float(data.time), img, None)
                session.observe_image(img, float(data.time))
                stage["frames"] += 1
                next_cam_t += camera_dt
                if on_frame is not None:
                    on_frame()
            drain_session_events()
            if float(data.time) - t0 > cap_s:
                break
    finally:
        data.ctrl[:] = 0.0
        drain_session_events()
    stage["end_abs_s"] = float(data.time)
    c2j = [int(v) for v in plant["channel_to_joint"]]
    stage["per_channel_on_time_s"] = [round(truth["per_joint_on_time_s"][j], 6)
                                      for j in c2j]
    excursion_deg = np.rad2deg(truth.pop("max_excursion_rad"))
    truth.pop("_on_run_s")
    truth["max_excursion_deg"] = np.round(excursion_deg, 4).tolist()
    truth["q_start_rad"] = (truth["q_start_rad"].tolist()
                            if truth["q_start_rad"] is not None else None)
    truth["declared_reference_deg"] = ref_deg.tolist()
    truth["q_start_minus_declared_ref_deg"] = np.round(
        np.rad2deg(np.asarray(truth["q_start_rad"]) - np.deg2rad(ref_deg)),
        4).tolist()
    max_id_cfg = float((scene.get("motor_identification") or {})
                       .get("max_excursion_deg", 1.5))
    truth["excursion_within_cap"] = bool(
        np.all(excursion_deg <= max_id_cfg))
    truth["excursion_cap_deg"] = max_id_cfg
    truth["contact_free"] = bool(truth["max_contacts"] == 0)
    truth["per_joint_on_time_s"] = [round(v, 6)
                                    for v in truth["per_joint_on_time_s"]]
    truth["note"] = ("evaluator-only independent truth (MuJoCo qpos/contact "
                     "counts, on-time per driven actuator); never fed to "
                     "MotorIdentificationSession")
    stage["safety_truth"] = truth

    if abort_reason is not None:
        raise MotorMappingStageError(
            f"identification aborted: {abort_reason}", session.snapshot(),
            stage, keeper)
    if session.failed_reason is not None:
        raise MotorMappingStageError(str(session.failed_reason),
                                     session.snapshot(), stage, keeper)
    if not session.done:
        raise MotorMappingStageError(
            f"motor identification watchdog: no result within {cap_s:.2f} s "
            "of physics time", session.snapshot(), stage, keeper)
    try:
        profile = session.result()
    except RuntimeError as exc:
        raise MotorMappingStageError(str(exc), session.snapshot(), stage,
                                     keeper) from exc
    return profile, session, stage, keeper


def save_mapping_events(events, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for ev in events:
            fh.write(json.dumps(ev, default=str) + "\n")
    return str(path)


def resolve_motor_mapping(args, manifest, scene, model, data, mj, obj_info,
                          rng, plant, artifact_dir,
                          renderer=None, on_frame=None, poll_control=None):
    """Identify (--identify-motors) or load (--motor-mapping) the mapping.

    Runs BEFORE any mount calibration.  Returns ``(mapping, scene_ctrl,
    block)`` where ``scene_ctrl = mapping.apply_scene(scene)`` carries the
    learned ``pulse_control.direction_signs`` (applied exactly once, in
    logical joint slots).  With neither flag the identity mapping is
    returned and the legacy scene dict is reused untouched.  Artifacts
    (input frames + event journal) are written even on failure.
    """
    artifact_dir = Path(artifact_dir)
    if not (args.identify_motors or args.motor_mapping):
        block = {
            "enabled": False, "mode": "identity",
            "note": ("no --identify-motors/--motor-mapping: identity mapping; "
                     "pulse_control.direction_signs and drive routing are "
                     "unchanged (legacy behavior)"),
        }
        return MotorMapping(), scene, block

    if args.motor_mapping:
        try:
            with open(args.motor_mapping) as fh:
                profile = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise MotorMappingStageError(
                f"cannot load motor mapping profile {args.motor_mapping}: "
                f"{exc}", None, {"mode": "loaded"})
        if not isinstance(profile, dict):
            raise MotorMappingStageError(
                f"motor mapping profile {args.motor_mapping} is not a JSON "
                "object", None, {"mode": "loaded"})
        try:
            mapping = MotorMapping.from_profile(profile, manifest)
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise MotorMappingStageError(
                f"motor mapping profile {args.motor_mapping} rejected: "
                f"{exc}", None, {"mode": "loaded"}) from exc
        block = {
            "enabled": True, "mode": "loaded",
            "result": "success",
            "profile_loaded_from": str(args.motor_mapping),
            "profile_source": profile.get("source"),
            "inferred": {
                "joint_to_channel": [int(v) for v in mapping.joint_to_channel],
                "direction_signs_logical": [int(v)
                                            for v in mapping.direction_signs],
                "index_note": ("zero-based raw electrical channel per "
                               "logical joint J1..J4; one-based ESP M = "
                               "electrical_channel + 1"),
            },
            "truth_agreement": mapping_truth_agreement(mapping, plant),
            "applied": ("pulse_control.direction_signs replaced by the "
                        "learned signs (once, logical slots); calibration "
                        "and goal drive vectors routed via "
                        "route_joint_drives"),
        }
        log(f"[motor-mapping] loaded profile {args.motor_mapping} "
            f"(joint_to_channel={block['inferred']['joint_to_channel']}, "
            f"direction_signs={block['inferred']['direction_signs_logical']})")
        return mapping, mapping.apply_scene(scene), block

    # --identify-motors: bounded discovery on the shared clock
    if renderer is None:
        camera = manifest_camera(manifest)
        with mj.Renderer(model, height=camera["height"],
                         width=camera["width"]) as owned_renderer:
            return resolve_motor_mapping(args, manifest, scene, model, data,
                                         mj, obj_info, rng, plant,
                                         artifact_dir, renderer=owned_renderer,
                                         on_frame=on_frame,
                                         poll_control=poll_control)
    try:
        profile, session, stage, keeper = run_motor_identification_stage(
            args, manifest, scene, model, data, mj, obj_info, rng, renderer,
            plant, on_frame=on_frame, poll_control=poll_control)
    except MotorMappingStageError as exc:
        frame_paths = (exc.keeper.save(artifact_dir / "mapping_frames")
                       if exc.keeper is not None else None)
        journal_path = save_mapping_events(exc.stage.get("events", []),
                                           artifact_dir / "mapping_events.jsonl")
        exc.input_frames = frame_paths
        exc.events_journal = journal_path
        raise
    frame_paths = keeper.save(artifact_dir / "mapping_frames")
    journal_path = save_mapping_events(stage.get("events", []),
                                       artifact_dir / "mapping_events.jsonl")
    save_path = (Path(args.save_motor_mapping) if args.save_motor_mapping
                 else artifact_dir / "motor_mapping.json")
    if not save_path.is_absolute():
        save_path = Path.cwd() / save_path
    # Provenance: this profile was identified in SIMULATION from rendered
    # pixels; it must never be represented as a real wiring measurement.
    profile = {**profile, "source": "simulation",
               "source_note": "identified in simulation from rendered "
                              "pixels + gyro; not a real wiring measurement"}
    try:
        mapping = MotorMapping.from_profile(profile, manifest)
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        # A produced profile that fails validation is a stage failure with
        # the full artifact set, not a traceback (original reason retained).
        err = MotorMappingStageError(
            f"identified profile rejected: {exc}", session.snapshot(), stage,
            keeper)
        err.input_frames = frame_paths
        err.events_journal = journal_path
        raise err from exc
    save_profile(profile, save_path)
    agreement = mapping_truth_agreement(mapping, plant)
    block = {
        "enabled": True, "mode": "identified",
        "result": "success",
        "reference_pose_deg": stage["reference_pose_deg"],
        "profile_saved_to": str(save_path),
        "profile_source": profile["source"],
        "inferred": {
            "joint_to_channel": [int(v) for v in mapping.joint_to_channel],
            "direction_signs_logical": [int(v)
                                        for v in mapping.direction_signs],
            "index_note": ("zero-based raw electrical channel per logical "
                           "joint J1..J4; one-based ESP M = "
                           "electrical_channel + 1"),
        },
        "quality": profile.get("quality"),
        "stage": stage,
        "session_snapshot": session.snapshot(),
        "truth_agreement": agreement,
        "input_frames": frame_paths,
        "events_journal": journal_path,
        "applied": ("pulse_control.direction_signs replaced by the learned "
                    "signs (once, logical slots); calibration and goal "
                    "drive vectors routed via route_joint_drives"),
    }
    log(f"[motor-mapping] identified joint_to_channel="
        f"{block['inferred']['joint_to_channel']} direction_signs="
        f"{block['inferred']['direction_signs_logical']} (truth agreement "
        f"{agreement['agrees']}); profile saved to {save_path}")
    return mapping, mapping.apply_scene(scene), block


# --------------------------------------------------------------------------
# headless evaluation
# --------------------------------------------------------------------------

def run_headless(args, manifest, scene, model, data, mj, obj_info, kin,
                 urdf_result, mount_truth, kin_check):
    output_dir = Path(args.output) if args.output else (SIM_DIR / "results" / "demo")
    if not os.path.isabs(output_dir):
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.identify_only:
        # No goal phase: skip target resolution entirely (a deliberately
        # unreachable TCP target must not fail an identify-only run).
        q0_rad, target_info = None, {"source": None, "target_deg": None,
                                     "tcp_ik": None}
    else:
        q0_rad, target_info = resolve_initial_target(args, manifest, kin)
    rng = np.random.default_rng(args.seed)
    imus = manifest_imus(manifest)
    camera = manifest_camera(manifest)
    occlusion = resolve_occlusion(args)

    cmd_queue = queue.Queue() if args.interactive else None
    state = {"stdin_open": True, "quit": False}
    if args.interactive:
        spawn_stdin_reader(cmd_queue)
        log("[interactive] stdin commands: 'target J1 J2 J3 J4' (deg), "
            "'stop', 'quit'")

    def poll_control():
        """Stop/quit checked EVERY physics step during discovery."""
        if cmd_queue is None:
            return None
        while True:
            try:
                item = cmd_queue.get_nowait()
            except queue.Empty:
                return None
            if item is None:            # stdin EOF: stop feeding
                state["stdin_open"] = False
                continue
            verb = str(item).strip().lower()
            if verb == "stop":
                return "user_stop"
            if verb == "quit":
                return "quit_command"
            log(f"[stdin] ignored during identification: {item!r}")

    # -- motor mapping: identify or load BEFORE any mount calibration ------
    try:
        mapping, scene_ctrl, mapping_block = resolve_motor_mapping(
            args, manifest, scene, model, data, mj, obj_info, rng,
            args.plant_truth, artifact_dir=output_dir,
            poll_control=poll_control)
    except MotorMappingStageError as exc:
        report = base_report(args, manifest, scene, model, obj_info,
                             urdf_result, mount_truth, target_info, occlusion)
        report["kinematics_check"] = kin_check
        report["motor_mapping"] = {
            "enabled": True,
            "mode": (exc.stage or {}).get("mode", "identified"),
            "result": "failed",
            "failed_reason": str(exc.reason), "stage": exc.stage,
            "session_snapshot": exc.snapshot,
            "profile_saved_to": None,
            "input_frames": exc.input_frames,
            "events_journal": exc.events_journal,
        }
        report["outcome"] = {
            "result": "identification_failed",
            "detail": "goal motion disabled after motor mapping failure",
            "exit_code": EXIT_MOTOR_MAPPING,
        }
        write_report(report, output_dir)
        fail(EXIT_MOTOR_MAPPING,
             f"{EXIT_MOTOR_MAPPING}: motor identification failed -- "
             f"{exc.reason}. Goal motion disabled; report at {output_dir}")

    if args.identify_only:
        log("== identify-only: motor mapping complete; no mount calibration, "
            "no goal actions ==")
        report = base_report(args, manifest, scene, model, obj_info,
                             urdf_result, mount_truth, target_info, occlusion)
        report["kinematics_check"] = kin_check
        report["motor_mapping"] = mapping_block
        report["outcome"] = {
            "result": "identified",
            "detail": ("--identify-only: stopped after the motor mapping "
                       "stage; no mount calibration and no goal actions"),
            "exit_code": EXIT_OK,
        }
        report["artifacts"] = {
            "report": str(output_dir / "report.json"),
            "motor_mapping": mapping_block.get("profile_saved_to"),
            "mapping_frames": mapping_block.get("input_frames"),
            "mapping_events": mapping_block.get("events_journal"),
        }
        write_report(report, output_dir)
        log(f"[identify-only] mapping "
            f"{(mapping_block.get('inferred') or {}).get('joint_to_channel')} "
            f"signs "
            f"{(mapping_block.get('inferred') or {}).get('direction_signs_logical')}"
            f"; report at {output_dir}")
        return report

    pcfg = pulse_config(scene_ctrl)

    calibration_block = None
    estimator = None
    if args.calibrate:
        log("== calibration stage: micro-motion probes, no goal controller ==")
        log(f"reference pose : {args.reference_pose_deg} deg (declared, "
            "physics starts at CAD0; no teleport)")
        with mj.Renderer(model, height=camera["height"],
                         width=camera["width"]) as renderer:
            try:
                profile, session, stage = run_calibration_stage(
                    args, manifest, scene_ctrl, model, data, mj, obj_info,
                    rng, renderer, mapping, args.plant_truth)
            except CalibrationStageError as exc:
                report = base_report(args, manifest, scene, model, obj_info,
                                     urdf_result, mount_truth, target_info,
                                     occlusion)
                report["kinematics_check"] = kin_check
                report["motor_mapping"] = mapping_block
                report["schema"] = "finger-run-report-2"
                report["calibration_stage"] = {
                    "enabled": True, "result": "failed",
                    "failed_reason": str(exc.reason), "stage": exc.stage,
                    "session_snapshot": exc.snapshot,
                    "profile_saved_to": None,
                }
                report["outcome"] = {
                    "result": "calibration_failed",
                    "detail": "goal motion disabled after calibration failure",
                    "exit_code": EXIT_CALIBRATION,
                }
                write_report(report, output_dir)
                fail(EXIT_CALIBRATION,
                     f"{EXIT_CALIBRATION}: calibration failed -- {exc}. "
                     f"Goal motion disabled; report at {output_dir}")
        # Drive-event logs must be readable across permutations: these
        # scheduler motors are LOGICAL joints; append the raw channel.
        annotate_motor_events(session.events, "logical_joint",
                              mapping.joint_to_channel)
        save_path = (Path(args.save_calibration) if args.save_calibration
                     else output_dir / "calibration.json")
        if not save_path.is_absolute():
            save_path = Path.cwd() / save_path
        save_profile(profile, save_path)
        try:
            estimator = estimator_from_profile(manifest, profile)
        except (RuntimeError, ValueError, KeyError) as exc:
            fail(EXIT_CALIBRATION,
                 f"{EXIT_CALIBRATION}: fitted profile rejected while building "
                 f"the calibrated estimator -- {exc}. Goal motion disabled; "
                 "no nominal fallback.")
        calibration_block = {
            "enabled": True, "result": "success",
            "stage": stage,
            "session_snapshot": session.snapshot(),
            "profile_summary": profile_summary(profile),
            "profile_saved_to": str(save_path),
        }
        truth = stage.get("safety_truth") or {}
        log(f"[calibration] success; profile saved to {save_path} "
            f"(quality: {profile_summary(profile).get('quality')}); truth "
            f"excursion {truth.get('max_excursion_deg')} deg (cap "
            f"{truth.get('excursion_cap_deg')}), contacts "
            f"{truth.get('max_contacts')} (contact_free "
            f"{truth.get('contact_free')})")
    else:
        loaded_profile = None
        if args.calibration:
            try:
                with open(args.calibration) as fh:
                    loaded_profile = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                fail(EXIT_CALIBRATION,
                     f"{EXIT_CALIBRATION}: cannot load calibration profile "
                     f"{args.calibration}: {exc}")
            if not isinstance(loaded_profile, dict):
                fail(EXIT_CALIBRATION,
                     f"{EXIT_CALIBRATION}: calibration profile "
                     f"{args.calibration} is not a JSON object")
            log(f"[calibration] loaded mount profile {args.calibration} "
                "(marker mounts only; camera relocalizes from fresh pixels)")
        try:
            estimator = est.PoseEstimator(manifest, use_imu=True,
                                          calibration=loaded_profile)
        except (RuntimeError, ValueError, KeyError) as exc:
            fail(EXIT_CALIBRATION,
                 f"{EXIT_CALIBRATION}: calibration profile rejected "
                 f"({args.calibration or 'nominal'}) -- {exc}. No nominal "
                 "fallback.")
        calibration_block = {
            "enabled": False,
            "profile_loaded_from": (str(args.calibration)
                                    if args.calibration else None),
        }

    physics_dt = float(model.opt.timestep)
    log("== headless pulse closed-loop run (no hardware, reference dynamics) ==")
    log(f"model        : {mneed(manifest, 'mjcf_path', 'model')} "
        f"(nq={model.nq}, nu={model.nu}, dt={physics_dt * 1e3:.3g} ms "
        f"-> {1.0 / physics_dt:.0f} Hz physics)")
    log(f"kinematics   : Pinocchio over URDF "
        f"({mneed(manifest, 'urdf_path', 'model')}), MuJoCo qpos = evaluator "
        "truth only")
    log(f"joints       : {obj_info['joints']}, actuators "
        f"{obj_info['actuators'].tolist()}, ctrl = channel-routed direction * "
        f"{drive_torque_of(scene).tolist()} Nm (mapping "
        f"{[int(v) for v in mapping.joint_to_channel]}, plant "
        f"{args.plant_truth['channel_to_joint']})")
    log("sensors      : " + "; ".join(
        f"{m['name']} {m['gyro_sensor']}/{m['accel_sensor']} "
        f"(sigma gyro={m['gyro_std_rad_s']} rad/s, "
        f"accel={m['accel_std_m_s2']} m/s^2)"
        for m in imus))
    log(f"camera       : '{camera['name']}' {camera['width']}x{camera['height']} "
        f"@ {args.camera_hz:.0f} Hz; controller sees estimator packets only")
    log(f"goal         : {target_info['source']} "
        f"{target_info['target_deg']} deg, tolerance "
        f"{pcfg.get('tolerance_deg')} deg, goal timeout "
        f"{pcfg.get('goal_timeout_s')} s, occlusion "
        f"{occlusion if occlusion[0] is not None else 'off'}")

    engine = PulseEngine(manifest, scene_ctrl, model, data, mj, obj_info,
                         args, estimator, rng, mapping, args.plant_truth)
    keeper = FrameKeeper(mid_target_s=(args.seconds or DEFAULT_SECONDS) / 2.0)
    rows = []
    fit_acc, tcp_acc = RMSEAcc(4), RMSEAcc(1)
    status_hist, id_counts = Counter(), Counter()
    occ_status = Counter()
    occ_fit, occ_tcp = RMSEAcc(4), RMSEAcc(1)
    state.update({"frames": 0, "occluded": 0, "calib": 0,
                  "first_calib_t": None, "pix_rmse": [],
                  "rank_deficient_frames": 0})

    def tcp_of(q_est):
        return np.asarray(kin.tcp_pose(np.asarray(q_est, dtype=float)),
                          dtype=float)[:3, 3]

    def occluded_at(rel_s):
        return (occlusion[0] is not None
                and occlusion[0] <= rel_s < occlusion[1])

    def trace_row(packet, snap, rel_s):
        result = packet["result"]
        q_true_deg = np.rad2deg(data.qpos[obj_info["qpos_adr"]]).copy()
        q_est = np.asarray(result["q_rad"], dtype=float)
        tcp_true = true_tcp_world(data, obj_info, model)
        tcp_err = float(np.linalg.norm(tcp_of(q_est) - tcp_true) * 1e3)
        err = snap["err_rad"]
        rmse = result.get("pixel_rmse")
        ids = list(result.get("observed_ids") or [])
        status = str(result.get("status"))
        rows.append([
            round(packet["t_s"], 6), round(rel_s, 6), int(packet["occluded"]),
            *np.round(q_true_deg, 4).tolist(),
            *np.round(np.rad2deg(q_est), 4).tolist(),
            *([""] * 4 if err is None else
              np.round(np.rad2deg(err), 4).tolist()),
            *np.round(snap["directions"], 3).tolist(),
            snap["state"], snap["pulse_motor"], snap["pulse_dir"],
            "" if snap["pulse_remaining_s"] is None
            else f"{snap['pulse_remaining_s']:.4f}",
            status, int(bool(result.get("camera_calibrated"))),
            "" if result.get("obs_rank") is None else int(result["obs_rank"]),
            ";".join(map(str, ids)),
            "" if rmse is None else f"{rmse:.3f}",
            *np.round(tcp_true, 6).tolist(), f"{tcp_err:.4f}",
        ])
        return q_true_deg, q_est, tcp_err, status, ids, rmse

    def absorb_packet(packet, rel_s):
        q_true_deg, q_est, tcp_err, status, ids, rmse = trace_row(
            packet, engine.trace_snapshot(), rel_s)
        state["frames"] += 1
        status_hist[status] += 1
        for mid in ids:
            id_counts[mid] += 1
        if packet["occluded"]:
            state["occluded"] += 1
            occ_status[status] += 1
            if status != "uninitialized":
                occ_fit.add(np.rad2deg(q_est) - q_true_deg)
                occ_tcp.add([tcp_err])
        if result_calibrated(packet):
            state["calib"] += 1
            if state["first_calib_t"] is None:
                state["first_calib_t"] = packet["t_s"]
        if result_rank_deficient(packet):
            state["rank_deficient_frames"] += 1
        if rmse is not None:
            state["pix_rmse"].append(float(rmse))
            fit_acc.add(np.rad2deg(q_est) - q_true_deg)
            tcp_acc.add([tcp_err])
        keeper.update(packet["t_s"], packet["img_est"], packet["detections"])

    def result_calibrated(packet):
        return bool(packet["result"].get("camera_calibrated"))

    def result_rank_deficient(packet):
        rank = packet["result"].get("obs_rank")
        return rank is not None and rank < 4

    def make_recovery_recorder():
        holder = {"rec": None}

        def maybe_record(rel_s, packet):
            if (occlusion[0] is not None and rel_s >= occlusion[1]
                    and holder["rec"] is None
                    and packet["result"].get("status") == "tracked"
                    and result_calibrated(packet)):
                holder["rec"] = {"t_abs_s": packet["t_s"],
                                 "latency_s": packet["t_s"] - goal_start_abs
                                 - occlusion[1]}

        return holder, maybe_record

    recovery_holder, recovery_record = make_recovery_recorder()

    goal_start_abs = None
    try:
        with mj.Renderer(model, height=camera["height"],
                         width=camera["width"]) as renderer:
            mujoco_forward(mj, model, data)
            goal_start_abs = float(data.time)
            engine.command_target(q0_rad, goal_start_abs, source="cli")
            rel0 = 0.0
            packet = engine.capture(renderer, goal_start_abs,
                                    occluded_at(rel0))
            absorb_packet(packet, rel0)
            recovery_record(rel0, packet)
            log("LOOP_READY")
            next_cam_t = goal_start_abs + engine.camera_dt
            schedule_idx = 0

            while (data.time - goal_start_abs < args.seconds - 1e-9
                   and not state["quit"]):
                engine.physics_step()
                if data.time + 1e-9 >= next_cam_t:
                    rel_s = float(data.time) - goal_start_abs
                    packet = engine.capture(renderer, float(data.time),
                                            occluded_at(rel_s))
                    absorb_packet(packet, rel_s)
                    recovery_record(rel_s, packet)
                    next_cam_t += engine.camera_dt
                schedule_idx = process_inputs(
                    engine, cmd_queue, args.schedule_entries, schedule_idx,
                    goal_start_abs, state)
                print_events(engine.drain_events())
    finally:
        data.ctrl[:] = 0.0

    recovery = recovery_holder["rec"]
    outcome, detail = goal_outcome(engine, state["quit"])
    final_q_true_deg = np.rad2deg(data.qpos[obj_info["qpos_adr"]]).copy()
    estimated_final_q_deg = (np.rad2deg(
        np.asarray(engine.pending.q_rad, dtype=float)).tolist()
        if engine.pending is not None else None)
    last_target_deg = (np.rad2deg(engine.last_target_rad).tolist()
                       if engine.last_target_rad is not None else None)
    estimated_final_error_deg = (
        (np.asarray(estimated_final_q_deg) - np.asarray(last_target_deg)).tolist()
        if estimated_final_q_deg is not None and last_target_deg is not None
        else None)
    truth_final_error_deg = (
        (final_q_true_deg - np.asarray(last_target_deg)).tolist()
        if last_target_deg is not None else None)

    # ---- artifacts -------------------------------------------------------
    trace_path = output_dir / "trace.csv"
    with open(trace_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(TRACE_COLUMNS)
        writer.writerows(rows)
    png_paths = keeper.save(output_dir)
    commands_path = output_dir / "commands.jsonl"
    with open(commands_path, "w") as fh:
        for ev in engine.events:
            fh.write(json.dumps(ev, default=str) + "\n")

    report = base_report(args, manifest, scene, model, obj_info, urdf_result,
                         mount_truth, target_info, occlusion)
    report["kinematics_check"] = kin_check
    report.update({
        "motor_mapping": mapping_block,
        "calibration_stage": calibration_block,
        "estimator": estimator_summary(
            state["frames"], fit_acc, tcp_acc, status_hist, id_counts,
            occlusion, recovery, occ_status, state["occluded"], occ_fit,
            occ_tcp),
        "control": {
            "mode": "pulse_closed_loop",
            "tolerance_deg": pcfg.get("tolerance_deg"),
            "goal_timeout_s": pcfg.get("goal_timeout_s"),
            "goal_start_abs_s": goal_start_abs,
            "goal_duration_s": args.seconds,
            "final_controller_state": engine.controller.state,
            "outcome": outcome,
            "outcome_detail": detail,
            "target_history": engine.target_history,
            "last_target_deg": last_target_deg,
            "estimated_final_q_deg": estimated_final_q_deg,
            "estimated_final_error_deg": estimated_final_error_deg,
            "truth_final_q_deg": final_q_true_deg.tolist(),
            "truth_final_error_deg": truth_final_error_deg,
            "error_note": "estimated error uses the last estimator packet vs "
                          "the last accepted goal; truth error is evaluator-"
                          "only (MuJoCo qpos) and never feeds control",
            "pulses": {
                **engine.pulse_stats,
                "stop_requests": engine.stop_requests,
                "scheduler_last_stop_abs_s": (
                    float(engine.controller.scheduler.last_stop_s)
                    if np.isfinite(engine.controller.scheduler.last_stop_s)
                    else None),
            },
            "controller_snapshot": engine.controller.snapshot(),
        },
        "safety": {
            "status_histogram": dict(status_hist),
            "frames": state["frames"],
            "occluded_frames": state["occluded"],
            "camera_calibrated_frames": state["calib"],
            "rank_deficient_frames": state["rank_deficient_frames"],
            "max_observation_age_s": pcfg.get("max_observation_age_s"),
            "gate_policy": "motion requires tracked + camera_calibrated + "
                           "obs_rank==4 + fresh observation; enforced inside "
                           "PulseController",
        },
        "artifacts": {
            "report": str(output_dir / "report.json"),
            "trace": str(trace_path),
            "frames": png_paths,
            "commands": str(commands_path),
        },
    })
    write_report(report, output_dir)
    print_summary(report, output_dir)

    if state["calib"] == 0 or sum(id_counts.values()) == 0:
        reason = ("camera never calibrated (ID0 PnP failed)"
                  if state["calib"] == 0 else "no markers ever detected")
        fail(EXIT_ESTIMATION,
             f"{EXIT_ESTIMATION}: estimation failed -- {reason} over "
             f"{state['frames']} frames; refusing to substitute the true "
             f"camera pose. See {output_dir}")
    if not report["kinematics_check"]["pass"]:
        fail(EXIT_MODEL,
             f"{EXIT_MODEL}: Pinocchio vs MuJoCo TCP mismatch (max "
             f"{report['kinematics_check']['max_err_mm']:.3f} mm > tol "
             f"{args.kin_tol_mm} mm) -- URDF/MJCF geometry disagreement")
    if not urdf_result.get("mujoco_loadable", False):
        fail(EXIT_MODEL, f"{EXIT_MODEL}: URDF not loadable: "
                         f"{urdf_result.get('error')}")
    exit_code = OUTCOME_EXIT.get(outcome, EXIT_UNREACHED)
    if exit_code != EXIT_OK:
        fail(exit_code,
             f"{exit_code}: goal {outcome} after {args.seconds:g} s -- "
             f"{detail}. Report saved to {output_dir}")
    return report


def default_occlusion(seconds):
    return (round(0.70 * seconds, 3), round(0.85 * seconds, 3))


def resolve_occlusion(args):
    """Occlusion window relative to the goal-phase start; None disables it."""
    if args.no_occlusion:
        return (None, None)
    if args.occlude:
        return tuple(args.occlude)
    if args.seconds is not None:
        return default_occlusion(args.seconds)
    return (None, None)


def mujoco_forward(mj, model, data):
    mj.mj_forward(model, data)


def base_report(args, manifest, scene, model, obj_info, urdf_result,
                mount_truth, target_info, occlusion):
    physics_dt = float(model.opt.timestep)
    ref = scene.get("reference_dynamics") or {}
    imus = manifest_imus(manifest)
    return {
        "schema": "finger-run-report-2",
        "mode": "headless",
        "virtual_only": True,
        "notes": {
            "hardware": "no serial/pyserial/hardware action; a pulse is a "
                        "timed direction+duration command, not real PWM or "
                        "microsecond pulse widths",
            "control": "single PulseController consumes ONLY PoseEstimator "
                       "packets (pixels + noisy 4-IMU packets); qpos/qvel/"
                       "site poses/true extrinsics never enter control",
            "dynamics": "MuJoCo motor actuators: ctrl = electrical direction "
                        "* fixed reference torque; reference values are NOT "
                        "identified worm-drive dynamics; not a sim2real claim",
            "reference_plant": {
                "drive_torque_Nm": ref.get("drive_torque_Nm"),
                "joint_damping_Nms": ref.get("joint_damping_Nms"),
                "gravity_compensation": ref.get("gravity_compensation"),
                "physics_dt_s": physics_dt,
            },
            "limits": "software joint bounds from manifest; out-of-range "
                      "targets are rejected explicitly, never clamped",
            "kinematics": "runtime FK/Jacobian: shared Pinocchio Kinematics "
                          "over the URDF; MuJoCo qpos used only as evaluator "
                          "ground truth",
            "fused_vs_vision": "single fused estimator (use_imu=True, stacked "
                               "imu_j1..imu_j4 sensor-frame gyro equations "
                               "through Pinocchio body Jacobians; per-sensor "
                               "quasi-static accel gate) feeds control and is "
                               "evaluated against truth; missing/stale/"
                               "out-of-order packets exclude that sensor and "
                               "are reported",
            "motor_mapping": "controller/calibration schedulers stay in "
                             "LOGICAL joint slots (zero-based 'motor'; the "
                             "learned pulse_control.direction_signs are "
                             "applied exactly once there); raw electrical "
                             "channel = joint_to_channel[motor]; one-based "
                             "ESP M = electrical_channel + 1. Discovery "
                             "scheduler events carry motor = RAW electrical "
                             "channel (index_space field marks each event). "
                             "Plant wiring truth (--plant-*) is evaluator-only.",
        },
        "config": {
            "seconds": args.seconds,
            "camera_hz": args.camera_hz,
            "physics_hz": 1.0 / physics_dt,
            "physics_dt_s": physics_dt,
            "seed": args.seed,
            "target_source": target_info["source"],
            "target_deg": target_info["target_deg"],
            "tcp_target": target_info["tcp_ik"],
            "interactive": bool(args.interactive),
            "schedule": args.schedule,
            "schedule_entries": args.schedule_entries,
            "occlusion_window_s": (list(occlusion)
                                   if occlusion[0] is not None else None),
            "occlusion_kind": "full-frame dropout: estimator sees black "
                              "frames; ground truth untouched",
            "imu_noise": {
                m["name"]: {"gyro_sensor": m["gyro_sensor"],
                            "accel_sensor": m["accel_sensor"],
                            "gyro_std_rad_s": m["gyro_std_rad_s"],
                            "accel_std_m_s2": m["accel_std_m_s2"]}
                for m in imus},
            "pulse_control_config": pulse_config(scene),
            "identify_motors": bool(args.identify_motors),
            "identify_only": bool(args.identify_only),
            "motor_mapping_flag": args.motor_mapping,
            "save_motor_mapping": args.save_motor_mapping,
            "plant_truth_injection": args.plant_truth,
            "motor_identification_config": scene.get("motor_identification"),
        },
        "model": {
            "mjcf": str(mneed(manifest, "mjcf_path", "model")),
            "urdf": str(mneed(manifest, "urdf_path", "model")),
            "nq": int(model.nq), "nu": int(model.nu),
            "joints": obj_info["joints"],
            "world_from_cad": world_from_cad(manifest).tolist(),
        },
        "mount_perturbation": mount_truth,
        "kinematics_check": None,
        "urdf_check": urdf_result,
        "motor_mapping": None,
        "calibration_stage": None,
        "estimator": None,
        "control": None,
        "safety": None,
        "artifacts": {},
    }


def profile_summary(profile):
    if not isinstance(profile, dict):
        return {"schema": None}
    return {
        "schema": profile.get("schema"),
        "quality": profile.get("quality"),
        "gyro_bias": profile.get("gyro_bias"),
        "session_camera_from_world_present": (
            profile.get("session_camera_from_world") is not None),
    }


def write_report(report, output_dir):
    with open(output_dir / "report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=_json_default)


def estimator_summary(n_frames, fit_acc, tcp_acc, statuses, id_counts,
                      occlusion, recovery, occ_statuses, n_occluded, occ_fit,
                      occ_tcp):
    return {
        "frames": n_frames,
        "joint_rmse_deg": fit_acc.rmse(),
        "j2_rmse_deg": ((fit_acc.rmse() or [None] * 4)[1]),
        "tcp_rmse_mm": ((tcp_acc.rmse() or [None])[0]),
        "rmse_over": "frames with a pixel fit (pixel_rmse not None); occlusion "
                     "frames excluded and reported separately",
        "status_histogram": dict(statuses),
        "ids_detected": dict(id_counts) if id_counts is not None
                        else "identical pixels to vision estimator",
        "occlusion": {
            "window_s": list(occlusion) if occlusion[0] is not None else None,
            "frames_occluded": n_occluded if occlusion[0] is not None else 0,
            "statuses_during": dict(occ_statuses),
            "recovery": recovery,
            "joint_rmse_deg": occ_fit.rmse(),
            "tcp_rmse_mm": (occ_tcp.rmse() or [None])[0],
            "rmse_over": "initialized predictions during actual image blackout",
        },
    }


def print_summary(report, output_dir):
    cal = report.get("calibration_stage") or {}
    mm = report.get("motor_mapping") or {}
    e = report.get("estimator") or {}
    c = report.get("control") or {}
    kc = report.get("kinematics_check") or {}
    outcome = c.get("outcome")
    log("\n== headless pulse closed-loop run finished ==")
    log(f"outcome    : {outcome} ({(c.get('outcome_detail') or '')}) "
        f"-> exit {OUTCOME_EXIT.get(outcome, EXIT_UNREACHED)}")
    if mm.get("enabled"):
        inferred = mm.get("inferred") or {}
        agree = (mm.get("truth_agreement") or {}).get("agrees")
        log(f"mapping    : {mm.get('mode')} {mm.get('result')} "
            f"joint_to_channel={inferred.get('joint_to_channel')} "
            f"direction_signs={inferred.get('direction_signs_logical')} "
            f"(truth agreement {agree}) "
            f"profile={mm.get('profile_saved_to') or mm.get('profile_loaded_from')}")
    if kc:
        log(f"kin check  : Pinocchio-vs-MuJoCo TCP zero "
            f"{kc['zero_pose_err_mm']:.4f} mm, max {kc['max_err_mm']:.4f} mm, "
            f"pass={kc['pass']}")
    log(f"urdf_check : loadable={(report.get('urdf_check') or {}).get('mujoco_loadable')} "
        f"{(report.get('urdf_check') or {}).get('error') or ''}")
    if cal.get("enabled"):
        log(f"calibration: {cal.get('result')} profile={cal.get('profile_saved_to')}")
    log(f"estimator  : RMSE deg "
        f"{[round(x, 3) for x in (e.get('joint_rmse_deg') or [])]} (J2 "
        f"{e.get('j2_rmse_deg') and round(e['j2_rmse_deg'], 3)}), TCP "
        f"{e.get('tcp_rmse_mm') and round(e['tcp_rmse_mm'], 3)} mm, statuses "
        f"{e.get('status_histogram')}")
    log(f"control    : final state {c.get('final_controller_state')}, pulses "
        f"{(c.get('pulses') or {}).get('started')} "
        f"(on-time {(c.get('pulses') or {}).get('total_on_time_s') and round(c['pulses']['total_on_time_s'], 3)} s), "
        f"estimated final err deg "
        f"{c.get('estimated_final_error_deg') and [round(x, 3) for x in c['estimated_final_error_deg']]}, "
        f"truth final err deg "
        f"{c.get('truth_final_error_deg') and [round(x, 3) for x in c['truth_final_error_deg']]}")
    log(f"artifacts  : {output_dir} (report.json, trace.csv, commands.jsonl, "
        "frame_*.png)")


# --------------------------------------------------------------------------
# viewer (same engine, same control code)
# --------------------------------------------------------------------------

def run_viewer(args, manifest, scene, model, data, mj, obj_info, kin,
               mount_truth):
    import mujoco
    import mujoco.viewer

    if args.identify_only:
        # No goal phase: a deliberately unreachable TCP target must not fail
        # an identify-only run.
        q0_rad, target_info = None, {"source": None, "target_deg": None,
                                     "tcp_ik": None}
    else:
        q0_rad, target_info = resolve_initial_target(args, manifest, kin)
    camera = manifest_camera(manifest)
    rng = np.random.default_rng(args.seed)
    occlusion = resolve_occlusion(args)

    cmd_queue = queue.Queue() if args.interactive else None
    if args.interactive:
        spawn_stdin_reader(cmd_queue)
        log("[interactive] stdin commands: 'target J1 J2 J3 J4' (deg), "
            "'stop', 'quit'")

    cap = (args.viewer_seconds if args.viewer_seconds > 0
           else (args.seconds if args.seconds is not None else None))
    log(f"[viewer] duration: {'unlimited (close the window)' if cap is None else f'{cap:g} s then auto-exit'}")
    log(f"[viewer] model: {mneed(manifest, 'mjcf_path', 'model')}, dt "
        f"{model.opt.timestep * 1e3:.3g} ms ({1.0 / model.opt.timestep:.0f} Hz "
        "physics)")
    log(f"[viewer] goal: {target_info['target_deg']} deg; keys: C toggles "
        f"camera (fixed '{camera['name']}' <-> free). Virtual only, no "
        "hardware action.")

    fixed_id = obj_info["camera_id"]
    state = {"fixed": fixed_id >= 0, "quit": False, "stdin_open": True}

    def key_callback(keycode):
        if keycode != ord("C"):
            return
        with viewer.lock():
            if state["fixed"] or fixed_id < 0:
                mujoco.mjv_defaultFreeCamera(model, viewer.cam)
            else:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = fixed_id
            state["fixed"] = not state["fixed"]

    outcome = "unfinished"
    engine = None
    try:
        with contextlib.ExitStack() as cleanup:
            # Offscreen renderer feeds the estimator; the native viewer is
            # only the display. Same pixels path as headless.
            renderer = cleanup.enter_context(
                mj.Renderer(model, height=camera["height"],
                            width=camera["width"]))
            viewer = mujoco.viewer.launch_passive(model, data,
                                                  key_callback=key_callback)
            # MuJoCo 3.17 close() requests daemon-thread exit; it does not
            # join it. Native finalization must finish before atexit calls
            # glfw.terminate().
            render_done = threading.Event()
            native_sim = viewer._sim()
            if native_sim is None:
                render_done.set()
            else:
                weakref.finalize(native_sim, render_done.set)
            del native_sim
            cleanup.callback(render_done.wait)
            cleanup.callback(viewer.close)
            if fixed_id >= 0 and state["fixed"]:
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = fixed_id

            def sync_frame():
                viewer.sync()

            def poll_control():
                """Viewer close / stop / quit checked EVERY physics step."""
                if not viewer.is_running():
                    return "viewer_closed"
                if cmd_queue is not None:
                    while True:
                        try:
                            item = cmd_queue.get_nowait()
                        except queue.Empty:
                            return None
                        if item is None:
                            state["stdin_open"] = False
                            continue
                        verb = str(item).strip().lower()
                        if verb == "stop":
                            return "user_stop"
                        if verb == "quit":
                            return "quit_command"
                        log(f"[stdin] ignored during identification: {item!r}")
                return None

            # -- motor mapping: identify or load BEFORE mount calibration --
            try:
                mapping, scene_ctrl, mapping_block = resolve_motor_mapping(
                    args, manifest, scene, model, data, mj, obj_info, rng,
                    args.plant_truth,
                    artifact_dir=Path.cwd() / "results",
                    renderer=renderer, on_frame=sync_frame,
                    poll_control=poll_control)
            except MotorMappingStageError as exc:
                fail(EXIT_MOTOR_MAPPING,
                     f"{EXIT_MOTOR_MAPPING}: motor identification failed -- "
                     f"{exc.reason}; goal motion disabled (session snapshot: "
                     f"{json.dumps(exc.snapshot, default=str)}); frames "
                     f"{exc.input_frames}, journal {exc.events_journal}")
            if args.identify_only:
                viewer.sync()
                log("== viewer identify-only: motor mapping complete; no "
                    "mount calibration, no goal actions ==")
                log(f"[identify-only] mapping "
                    f"{(mapping_block.get('inferred') or {}).get('joint_to_channel')} "
                    f"signs "
                    f"{(mapping_block.get('inferred') or {}).get('direction_signs_logical')}"
                    f"; profile "
                    f"{mapping_block.get('profile_saved_to')}")
                return EXIT_OK

            estimator = None
            if args.calibrate:
                log("== viewer calibration stage: micro-motion probes ==")

                try:
                    profile, session, stage = run_calibration_stage(
                        args, manifest, scene_ctrl, model, data, mj, obj_info,
                        rng, renderer, mapping, args.plant_truth,
                        on_frame=sync_frame)
                except CalibrationStageError as exc:
                    fail(EXIT_CALIBRATION,
                         f"{EXIT_CALIBRATION}: calibration failed -- "
                         f"{exc.reason}; goal motion disabled "
                         f"(session snapshot: "
                         f"{json.dumps(exc.snapshot, default=str)})")
                # Logical-joint scheduler motors -> annotate raw channels.
                annotate_motor_events(session.events, "logical_joint",
                                      mapping.joint_to_channel)
                save_path = (Path(args.save_calibration)
                             if args.save_calibration
                             else Path.cwd() / "results" / "calibration.json")
                if not save_path.is_absolute():
                    save_path = Path.cwd() / save_path
                save_profile(profile, save_path)
                estimator = estimator_from_profile(manifest, profile)
                log(f"[calibration] success; profile saved to {save_path}")
            else:
                loaded_profile = None
                if args.calibration:
                    try:
                        with open(args.calibration) as fh:
                            loaded_profile = json.load(fh)
                    except (OSError, json.JSONDecodeError) as exc:
                        fail(EXIT_CALIBRATION,
                             f"{EXIT_CALIBRATION}: cannot load calibration "
                             f"profile {args.calibration}: {exc}")
                    if not isinstance(loaded_profile, dict):
                        fail(EXIT_CALIBRATION,
                             f"{EXIT_CALIBRATION}: calibration profile "
                             f"{args.calibration} is not a JSON object")
                    log(f"[calibration] loaded mount profile "
                        f"{args.calibration}; camera relocalizes from pixels")
                try:
                    estimator = est.PoseEstimator(manifest, use_imu=True,
                                                  calibration=loaded_profile)
                except (RuntimeError, ValueError, KeyError) as exc:
                    fail(EXIT_CALIBRATION,
                         f"{EXIT_CALIBRATION}: calibration profile rejected "
                         f"-- {exc}. No nominal fallback.")

            engine = PulseEngine(manifest, scene_ctrl, model, data, mj,
                                 obj_info, args, estimator, rng, mapping,
                                 args.plant_truth)
            mujoco.mj_forward(model, data)
            viewer.sync()
            goal_start_abs = float(data.time)
            engine.command_target(q0_rad, goal_start_abs, source="cli")
            packet = engine.capture(renderer, goal_start_abs, False)
            viewer.sync()
            log("LOOP_READY")
            log("VIEWER_READY")
            next_cam_t = goal_start_abs + engine.camera_dt
            schedule_idx = 0
            last_sync = data.time

            while viewer.is_running() and not state["quit"]:
                engine.physics_step()
                if data.time + 1e-9 >= next_cam_t:
                    rel_s = float(data.time) - goal_start_abs
                    occluded = (occlusion[0] is not None
                                and occlusion[0] <= rel_s < occlusion[1])
                    engine.capture(renderer, float(data.time), occluded)
                    next_cam_t += engine.camera_dt
                schedule_idx = process_inputs(
                    engine, cmd_queue, args.schedule_entries, schedule_idx,
                    goal_start_abs, state)
                print_events(engine.drain_events())
                if data.time - last_sync >= 1.0 / DEFAULT_CAMERA_HZ:
                    viewer.sync()
                    last_sync = data.time
                if cap is not None and data.time - goal_start_abs >= cap:
                    break
                time.sleep(0.0005)
    finally:
        data.ctrl[:] = 0.0

    if engine is not None:
        outcome, detail = goal_outcome(engine, state["quit"])
        log(f"[viewer] closed at simulated t={data.time:.3f} s "
            f"({'smoke cap reached' if cap is not None else 'window closed'}); "
            f"outcome {outcome} ({detail})")
    else:
        log(f"[viewer] closed at simulated t={data.time:.3f} s")
    return EXIT_OK


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    setup_gl(args.viewer)
    import mujoco

    manifest = build_model()
    mjcf_path, urdf_path = manifest_paths(manifest)

    with open(SIM_DIR / "scene_config.json") as fh:
        scene = json.load(fh)
    pulse_config(scene)
    drive_torque_of(scene)

    kin = Kinematics(manifest)

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    mount_truth = None
    if args.perturb_mounts:
        mount_kwargs = {}
        if args.camera_offset_m is not None:
            mount_kwargs["camera_translation_m"] = np.asarray(
                args.camera_offset_m, dtype=float)
        if args.camera_rotation_deg is not None:
            mount_kwargs["camera_rotation_deg"] = np.asarray(
                args.camera_rotation_deg, dtype=float)
        mount_truth = apply_simulated_mount_errors(model, manifest,
                                                   seed=args.seed,
                                                   **mount_kwargs)
        log(f"[perturb] simulated camera/marker mount errors injected "
            f"(seed {args.seed}); truth kept evaluator-only")
    data = mujoco.MjData(model)
    obj_info = resolve_objects(model, manifest, scene)
    if model.nq == 0:
        fail(EXIT_MODEL, f"{EXIT_MODEL}: model has no scalar joints")

    kin_check = kinematics_crosscheck(model, data, manifest, obj_info, kin,
                                      tol_mm=args.kin_tol_mm)
    if not kin_check["pass"]:
        print(json.dumps(kin_check, indent=2), file=sys.stderr)
        fail(EXIT_MODEL, f"{EXIT_MODEL}: Pinocchio (URDF) vs MuJoCo tip_tcp "
                         f"mismatch (max {kin_check['max_err_mm']:.3f} mm) -- "
                         "fix the model before evaluating estimators")
    urdf_result = urdf_check(urdf_path)
    if not urdf_result["mujoco_loadable"]:
        log(f"[run] warning: URDF check failed: {urdf_result.get('error')}")

    mujoco.mj_resetData(model, data)
    if args.viewer:
        viewer_result = run_viewer(args, manifest, scene, model, data, mujoco,
                                   obj_info, kin, mount_truth)
        if not urdf_result["mujoco_loadable"]:
            fail(EXIT_MODEL, f"{EXIT_MODEL}: URDF not loadable: "
                             f"{urdf_result.get('error')}")
        return viewer_result

    args.seconds = args.seconds if args.seconds is not None else DEFAULT_SECONDS
    run_headless(args, manifest, scene, model, data, mujoco, obj_info, kin,
                 urdf_result, mount_truth, kin_check)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
