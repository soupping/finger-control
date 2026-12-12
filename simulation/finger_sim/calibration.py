"""Startup camera + micro-motion mount calibration (simulation only).

Includes evaluator mount-error injection (`apply_simulated_mount_errors`),
bounded single-joint micro-motion collection (`CalibrationSession`),
joint least-squares fitting (`_fit`), and schema-checked profile loading.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pinocchio as pin
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .estimation import _invert
from .marker_detection import ArucoDetector
from .kinematics import Kinematics

__all__ = [
    "CalibrationSession",
    "apply_marker_calibration",
    "apply_simulated_mount_errors",
    "calibrated_manifest",
    "manifest_imus",
    "tip_imu",
    "PROFILE_SCHEMA",
]

PROFILE_SCHEMA = "finger-calibration-1"

# Contract defaults for the simulated startup camera mounting error.
_DEFAULT_CAMERA_TRANSLATION_M = (0.02, -0.015, 0.01)
_DEFAULT_CAMERA_ROTATION_DEG = (3.0, -4.0, 2.0)

# One-directional micro probes per joint, electrical pulse directions in
# manifest joint order (+3 pulses, -3, -3, +3).
_PROBE_DIRECTIONS = (1, -1, -1, 1)

_CAL_KEYS = (
    "stationary_s",
    "pulse_s",
    "pulse_count",
    "settle_s",
    "max_excursion_deg",
    "min_excitation_deg",
    "max_on_time_per_joint_s",
)

# Fit parameter groups: camera (rot3, t3) then per marker 1..4 (rot3, t3).
_PRIOR_SIGMA = {"cam_rot_rad": 0.10, "cam_t_m": 0.03, "marker_rot_rad": 0.05, "marker_t_m": 0.003}
_PRIOR_WEIGHT = 0.3
_BOUNDS_CAM = (0.20, 0.06)      # rad, m
_BOUNDS_MARKER = (0.09, 0.006)  # rad (~5.2 deg), m


# ---------------------------------------------------------------------------
# small SE(3) helpers
# ---------------------------------------------------------------------------
def _se3_exp(xi: np.ndarray) -> np.ndarray:
    """SE(3) exponential via Pinocchio; public input is angular then linear."""
    xi = np.asarray(xi, dtype=float).reshape(6)
    return np.asarray(pin.exp6(pin.Motion(np.r_[xi[3:], xi[:3]])).homogeneous)


def _as_T(value: Any, name: str) -> np.ndarray:
    T = np.asarray(value, dtype=float).reshape(4, 4)
    if not np.all(np.isfinite(T)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    return T


def _wxyz_to_R(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = np.asarray(quat_wxyz, dtype=float).reshape(4)
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _R_to_wxyz(R: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(np.asarray(R, dtype=float)).as_quat()
    return np.array([w, x, y, z])


# ---------------------------------------------------------------------------
# manifest IMU accessors (the 4 per-joint 6-axis units; no scene fallback)
# ---------------------------------------------------------------------------
def manifest_imus(manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Validate and index ``manifest["imus"]`` (imu_j1..imu_j4, J1..J4).

    Returns ``{name: entry}`` with each entry carrying ``name``, ``joint``,
    ``body``, ``site_name``, ``T_body_sensor`` (body<-sensor 4x4), flat
    ``gyro_noise_std_rad_s`` / ``accel_noise_std_m_s2`` and MuJoCo
    ``sensor_names`` {gyro, accel}.  Fails fast on any contract violation --
    there is no single-IMU fallback.
    """
    imus = manifest.get("imus")
    if not isinstance(imus, list) or len(imus) != 4:
        raise ValueError("manifest is missing 'imus' as a 4-entry list "
                         "(imu_j1..imu_j4); model/manifest contract violated")
    by_name: Dict[str, Dict[str, Any]] = {}
    for k, imu in enumerate(imus):
        if not isinstance(imu, dict):
            raise ValueError(f"manifest['imus'][{k}] must be an object")
        for key in ("name", "body", "T_body_sensor", "gyro_noise_std_rad_s",
                    "accel_noise_std_m_s2", "sensor_names"):
            if key not in imu:
                raise ValueError(f"manifest['imus'][{k}] is missing '{key}'; "
                                 "model/manifest contract violated")
        name = str(imu["name"])
        if name in by_name:
            raise ValueError(f"duplicate manifest imu name {name!r}")
        T = _as_T(imu["T_body_sensor"], f"manifest['imus'][{k}].T_body_sensor")
        if np.linalg.norm(T[:3, :3].T @ T[:3, :3] - np.eye(3)) > 1e-6:
            raise ValueError(f"manifest['imus'][{k}] ({name}) T_body_sensor "
                             "rotation is not orthonormal")
        by_name[name] = imu
    missing = [f"imu_j{i}" for i in range(1, 5) if f"imu_j{i}" not in by_name]
    if missing:
        raise ValueError(f"manifest['imus'] is missing entries: {missing}")
    return by_name


def tip_imu(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """The ``imu_j4`` tip entry, selected EXPLICITLY by name.

    The micro-motion calibration/motor-mapping safety logic (bias window,
    excursion guard, PCA axis check) is tied to the tip sensor whose
    ``T_body_sensor`` equals the historical link4 back-side mount; it must
    never silently degrade to "whatever IMU is first".
    """
    return manifest_imus(manifest)["imu_j4"]


# ---------------------------------------------------------------------------
# evaluator-side ground-truth injection (never visible to estimator/optimizer)
# ---------------------------------------------------------------------------
def apply_simulated_mount_errors(
    model: Any,
    manifest: Dict[str, Any],
    seed: int = 1,
    camera_translation_m: Optional[Sequence[float]] = None,
    camera_rotation_deg: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Inject controlled mounting errors into the compiled ``MjModel``.

    Modifies ONLY: the fixed camera pose and the marker/tab *visual* geoms of
    moving IDs 1..4.  The manifest is left nominal; ID0 stays the fixed
    anchor; the IMU mount is untouched.  ``seed`` drives ONLY the marker
    mount errors (deterministic per seed); the camera error comes solely from
    ``camera_translation_m`` / ``camera_rotation_deg`` (nominal MuJoCo camera
    local frame; intrinsic xyz roll/pitch/yaw in degrees), so the same seed
    with different camera args = identical mounts, moved camera.

    Returns the actual injected values, for EVALUATION ONLY.  Callers must
    never pass this truth into the estimator or the calibration optimizer.
    """
    import mujoco

    t_cam = (_DEFAULT_CAMERA_TRANSLATION_M if camera_translation_m is None
             else np.asarray(camera_translation_m, dtype=float).reshape(3))
    r_cam_deg = (_DEFAULT_CAMERA_ROTATION_DEG if camera_rotation_deg is None
                 else np.asarray(camera_rotation_deg, dtype=float).reshape(3))
    if not (np.all(np.isfinite(t_cam)) and np.all(np.isfinite(r_cam_deg))):
        raise ValueError("camera perturbation args must be finite")

    rng = np.random.default_rng(seed)
    cam_name = str(manifest["camera"]["name"])
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise ValueError(f"camera {cam_name!r} not found in model")

    p0 = np.array(model.cam_pos[cid], dtype=float)
    R0 = _wxyz_to_R(model.cam_quat[cid])
    R_err = Rotation.from_euler("XYZ", r_cam_deg, degrees=True).as_matrix()
    model.cam_pos[cid] = p0 + R0 @ t_cam
    model.cam_quat[cid] = _R_to_wxyz(R0 @ R_err)

    # cv-convention ground truth: R_cv = R_mjc @ diag(1,-1,-1)
    F = np.diag([1.0, -1.0, -1.0])
    T_cv_nom = _as_T(manifest["camera"]["world_from_camera_cv"], "world_from_camera_cv")
    T_cv_pert = np.eye(4)
    T_cv_pert[:3, :3] = R0 @ R_err @ F
    T_cv_pert[:3, 3] = p0 + R0 @ t_cam

    markers = {int(m["id"]): m for m in manifest["markers"]}
    truth_markers: Dict[str, Any] = {}
    for mid in (1, 2, 3, 4):
        m = markers[mid]
        T_bm_nom = _as_T(m["T_body_marker"], f"T_body_marker[{mid}]")
        t_m = np.clip(rng.normal(0.0, 5e-4, 3), -1e-3, 1e-3)
        rv = rng.normal(0.0, np.deg2rad(1.2), 3)
        nrm = float(np.linalg.norm(rv))
        if nrm > np.deg2rad(3.0):
            rv *= np.deg2rad(3.0) / nrm
        R_m = Rotation.from_rotvec(rv).as_matrix()

        # rigid map of the whole tab assembly (backing plate + texture) in body frame
        for geom_name in (f"tab_{mid}", f"marker_{mid}"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            if gid < 0:
                raise ValueError(f"geom {geom_name!r} not found in model")
            pg = np.array(model.geom_pos[gid], dtype=float)
            Rg = _wxyz_to_R(model.geom_quat[gid])
            model.geom_pos[gid] = R_m @ pg + t_m
            model.geom_quat[gid] = _R_to_wxyz(R_m @ Rg)

        T_bm_pert = np.eye(4)
        T_bm_pert[:3, :3] = T_bm_nom[:3, :3] @ R_m
        T_bm_pert[:3, 3] = T_bm_nom[:3, :3] @ t_m + T_bm_nom[:3, 3]
        truth_markers[str(mid)] = {
            "delta_translation_marker_frame_m": [float(v) for v in t_m],
            "delta_rotation_deg": [float(v) for v in np.rad2deg(rv)],
            "T_body_marker_nominal": T_bm_nom.tolist(),
            "T_body_marker_perturbed": T_bm_pert.tolist(),
        }

    return {
        "schema": "finger-mount-error-truth-1",
        "seed": int(seed),
        "camera": {
            "translation_camera_frame_m": [float(v) for v in np.asarray(t_cam)],
            "rotation_deg_xyz": [float(v) for v in np.asarray(r_cam_deg)],
            "world_from_camera_cv_nominal": T_cv_nom.tolist(),
            "world_from_camera_cv_perturbed": T_cv_pert.tolist(),
            "frame_note": ("translation (m) and intrinsic xyz rotation (deg) applied in the "
                           "nominal MuJoCo camera local frame; cv truth uses R_cv=R_mjc*diag(1,-1,-1)"),
        },
        "markers": truth_markers,
        "note": ("EVALUATION TRUTH ONLY: never feed these corrections to PoseEstimator or "
                 "the calibration optimizer."),
    }


# ---------------------------------------------------------------------------
# profile loading
# ---------------------------------------------------------------------------
def _profile_binding(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Mechanical assembly identity of a manifest.

    Deliberately EXCLUDES the scene-config hash, camera pose/intrinsics and
    control gains: moving the camera between startups or retuning control
    must NOT invalidate the same mechanical assembly profile.
    """
    return {
        "joint_frame": {
            "joint_names": [str(j["name"]) for j in manifest["joints"]],
            "joint_roles": [str(j.get("role", "")) for j in manifest["joints"]],
        },
        "marker_dictionary": str(manifest["marker_dictionary"]),
        "markers": {
            str(int(m["id"])): {"body": str(m["body"]),
                                "marker_size_m": float(m["marker_size_m"])}
            for m in manifest["markers"]
        },
    }


def _validate_profile_binding(manifest: Dict[str, Any], profile: Dict[str, Any]) -> None:
    if not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA:
        raise ValueError(f"profile schema must be {PROFILE_SCHEMA!r}")
    binding = profile.get("model_binding")
    if not isinstance(binding, dict):
        raise ValueError("profile is missing model_binding")
    expected = _profile_binding(manifest)
    if binding.get("joint_frame") != expected["joint_frame"]:
        raise ValueError("profile joint frame (names/roles) does not match this manifest; "
                         "refusing to apply a calibration from a different mechanism")
    if binding.get("markers") != expected["markers"] or \
            binding.get("marker_dictionary") != expected["marker_dictionary"]:
        raise ValueError("profile marker id/parent/size binding does not match this manifest; "
                         "refusing to apply a mismatched assembly profile")


def calibrated_manifest(manifest: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    """Validated deep copy of ``manifest`` with fitted marker1..4 mounts.

    REPLACE semantics: ``T_body_marker`` is overwritten with the profile's
    absolute fitted matrices (not composed with the given manifest's values),
    so application is idempotent.  The canonical integration is to pass the
    NOMINAL manifest (e.g. ``PoseEstimator(nominal_manifest, calibration=...)``
    which calls this internally); pre-applying ``apply_marker_calibration``
    first is harmless but redundant.  Marker 0 (fixed board anchor) and all
    camera state stay nominal.  The plant (MuJoCo model / Pin joint geometry)
    is never touched here.
    """
    _validate_profile_binding(manifest, profile)
    out = copy.deepcopy(manifest)
    fitted = profile.get("fitted_markers", {})
    for m in out["markers"]:
        mid = int(m["id"])
        if mid == 0:
            continue
        entry = fitted.get(str(mid))
        if not isinstance(entry, dict) or "T_body_marker" not in entry:
            raise ValueError(f"profile is missing fitted T_body_marker for marker {mid}")
        T = _as_T(entry["T_body_marker"], f"fitted T_body_marker[{mid}]")
        if np.linalg.norm(T[:3, :3].T @ T[:3, :3] - np.eye(3)) > 1e-6:
            raise ValueError(f"fitted T_body_marker[{mid}] rotation is not orthonormal")
        m["T_body_marker"] = T.tolist()
    quality = profile.get("quality", {})
    out["calibration_applied"] = {
        "schema": PROFILE_SCHEMA,
        "markers": [1, 2, 3, 4],
        "reprojection_rmse_px": quality.get("reprojection_rmse_px_after"),
        "camera_note": ("profile carries session_camera_from_world for the fitting session "
                        "only; every startup relocalizes the camera from fresh pixels"),
    }
    return out


def apply_marker_calibration(manifest: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    """Contract API: new manifest dict with fitted marker1..4 T_body_marker."""
    return calibrated_manifest(manifest, profile)


# ---------------------------------------------------------------------------
# calibration session
# ---------------------------------------------------------------------------
class CalibrationSession:
    """Bounded micro-motion mount calibration driven only by pixels + gyro.

    The caller (runner) owns the physics loop: every physics step call
    ``tick(data.time)`` and ``observe_imu(imu_packets, data.time)`` (the
    runner builds the per-IMU packet dict from noisy MuJoCo sensordata;
    this session's safety logic consumes only the ``imu_j4`` tip packet),
    feed ``observe_image(bgr, data.time)`` on camera frames, and apply
    ``session.scheduler.directions * reference_torque`` to the mapped
    actuators.  The session never sees MjData, qpos, or true extrinsics.

    Phases: ``bias`` (stationary gyro bias + full-marker authorization gate),
    ``probe`` (per joint: pulse_count one-directional pulses with settle after
    every pulse), then ``ready`` (``done``; ``result()`` runs the SciPy fit).
    """

    def __init__(
        self,
        manifest: Dict[str, Any],
        config: Dict[str, Any],
        reference_q_rad: Sequence[float],
        direction_signs: Sequence[int],
    ):
        if not isinstance(config, dict) or "calibration" not in config:
            raise ValueError("config must be the full scene dict containing 'calibration'")
        cal = config["calibration"]
        missing = [k for k in _CAL_KEYS if k not in cal]
        if missing:
            raise ValueError(f"scene_config.calibration is missing keys: {missing}")
        pc = config.get("pulse_control")
        if not isinstance(pc, dict):
            raise ValueError("scene_config.pulse_control is required for pulse bounds")

        self.manifest = manifest
        self.config = copy.deepcopy(cal)
        self.pulse_control = copy.deepcopy(pc)
        self.reference_q_rad = np.asarray(reference_q_rad, dtype=float).reshape(-1)
        if self.reference_q_rad.size != len(manifest["joints"]):
            raise ValueError("reference_q_rad must declare one angle per manifest joint")
        if not np.all(np.isfinite(self.reference_q_rad)):
            raise ValueError("reference_q_rad must be finite")
        self.direction_signs = np.asarray(direction_signs, dtype=int).reshape(-1)
        if self.direction_signs.size != len(manifest["joints"]) or \
                not np.all(np.abs(self.direction_signs) == 1):
            raise ValueError("direction_signs must be +/-1 per manifest joint")

        cam = manifest["camera"]
        self._K = np.asarray(cam["K"], dtype=float).reshape(3, 3)
        self._dist = np.asarray(cam.get("distortion", np.zeros(5)), dtype=float).reshape(-1)
        self._markers = list(manifest["markers"])
        self._marker_by_id = {int(m["id"]): m for m in self._markers}
        self._expected_ids = sorted(self._marker_by_id)
        self._aruco = ArucoDetector(str(manifest["marker_dictionary"]))

        # pulse scheduler: shared bounds, calibration pulse duration
        pulse_s = float(cal["pulse_s"])
        if not (float(pc["min_pulse_s"]) <= pulse_s <= float(pc["max_pulse_s"])):
            raise ValueError(
                f"calibration pulse_s={pulse_s} outside pulse_control bounds "
                f"[{pc['min_pulse_s']}, {pc['max_pulse_s']}]")
        self._pulse_s = pulse_s
        self._pulse_count = int(cal["pulse_count"])
        self._settle_s = float(cal["settle_s"])
        self._stationary_s = float(cal["stationary_s"])
        self._max_excursion = np.deg2rad(float(cal["max_excursion_deg"]))
        self._min_excitation = np.deg2rad(float(cal["min_excitation_deg"]))
        self._max_on_time = float(cal["max_on_time_per_joint_s"])
        self._probe_dirs = list(_PROBE_DIRECTIONS)
        ranges = np.asarray([j["range_rad"] for j in manifest["joints"]], dtype=float)
        if (np.any(self.reference_q_rad - self._max_excursion < ranges[:, 0])
                or np.any(self.reference_q_rad + self._max_excursion > ranges[:, 1])):
            raise ValueError("reference pose lacks the micro-motion safety margin")
        self._pixel_sigma = float(cal.get("pixel_sigma_px", 1.0))
        self._fit_max_rmse_px = float(cal.get("fit_max_rmse_px", 2.5))
        self._fit_max_nfev = int(cal.get("fit_max_nfev", 400))
        self._gyro_gate = max(
            6.0 * float(tip_imu(manifest)["gyro_noise_std_rad_s"]), 0.02)

        from .control import PulseCommand, PulseScheduler  # deferred: lands with pulse control
        self._PulseCommand = PulseCommand
        self.scheduler = PulseScheduler(pc)

        # stage budget (absolute data.time clock)
        self.expected_duration_s = (
            self._stationary_s + len(manifest["joints"]) * len(self._probe_dirs)
            * self._pulse_count * (self._pulse_s + self._settle_s) + self._settle_s)
        self._deadline_margin_s = 0.5
        self._t0: Optional[float] = None

        # state
        self.phase = "bias"
        self.done = False
        self.failed_reason: Optional[str] = None
        self.events: List[Dict[str, Any]] = []
        self._gyro_t: List[float] = []
        self._gyro_w: List[np.ndarray] = []
        self._images: List[Tuple[float, Dict[int, np.ndarray]]] = []
        self._full_frame_seen = False
        self._motion_authorized = False
        self._bias: Optional[np.ndarray] = None
        self._probe_idx = 0
        self._direction_idx = 0
        self._gyro_q = self.reference_q_rad.copy()
        self._on_time_by_joint = np.zeros(len(manifest["joints"]))
        self._pulse_started_s = None
        self._probe_path_rad = 0.0
        self._latest_s = 0.0
        self._pulses_done = 0
        self._probe_t0: Optional[float] = None
        self._settle_until: Optional[float] = None
        self._next_start_s: Optional[float] = None
        self._pulse_was_active = False
        self._probe_records: List[Dict[str, Any]] = []
        self._cmd_id = 0
        self._result: Optional[Dict[str, Any]] = None
        self._kin: Optional[Kinematics] = None

    # ------------------------------------------------------------------ #
    # inputs
    # ------------------------------------------------------------------ #
    def observe_imu(self, imu_measurements: Dict[str, Dict[str, Any]],
                    timestamp_s: Optional[float] = None) -> None:
        """Consume the multi-IMU packet dict; safety path uses ONLY ``imu_j4``.

        The tip packet is selected explicitly by name (its mount carries the
        historical micro-motion logic; all stop/excursion budgets are
        unchanged).  A missing tip packet simply records no sample -- if the
        tip stream stays absent, the ``tick`` stale check fails the session,
        exactly like a sensor dropout before.  A tip packet with a
        non-finite vector or a regressed stamp FAILS the session: a wrong
        packet must not poison the excursion guard.
        """
        if self.done or self.failed_reason:
            return
        packet = (imu_measurements or {}).get("imu_j4")
        if not isinstance(packet, dict):
            return  # no tip sample this step; stale check in tick() guards
        w = np.asarray(packet.get("gyro_sensor_rad_s"), dtype=float).reshape(-1)
        if w.size != 3 or not np.all(np.isfinite(w)):
            self._fail("invalid_gyro_packet")
            return
        raw_t = packet.get("timestamp_s")
        t = float(raw_t) if raw_t is not None else float(timestamp_s)
        if not np.isfinite(t):
            self._fail("invalid_gyro_packet")
            return
        if self._gyro_t and t <= self._gyro_t[-1]:
            self._fail(f"nonmonotonic_imu:t={t:.6f}")
            return
        self._anchor_t0(t)
        self._gyro_t.append(t)
        self._gyro_w.append(w)
        if self.phase == "probe" and self._probe_t0 is not None and self._bias is not None:
            speed = float(np.linalg.norm(w - self._bias))
            if len(self._gyro_t) > 1 and speed > self._gyro_gate:
                self._probe_path_rad += speed * (t - self._gyro_t[-2])
            conservative_excursion = (
                abs(self._gyro_q[self._probe_idx] - self.reference_q_rad[self._probe_idx])
                + self._probe_path_rad)
            if conservative_excursion > self._max_excursion:
                self._fail(f"live_excursion_exceeded:joint{self._probe_idx}")

    def observe_image(self, image_bgr: Optional[np.ndarray], timestamp_s: float) -> None:
        if self.done or self.failed_reason:
            return
        t = float(timestamp_s)
        if self._images and t <= self._images[-1][0]:
            self._fail(f"nonmonotonic_image:t={t:.6f}")
            return
        self._anchor_t0(t)
        vis = self._aruco.detect(image_bgr) if image_bgr is not None else {}
        vis = {int(i): np.asarray(c, dtype=float).reshape(4, 2) for i, c in vis.items()
               if int(i) in self._marker_by_id and np.all(np.isfinite(c))}
        full = all(mid in vis for mid in self._expected_ids)
        if full:
            self._full_frame_seen = True
        elif self._full_frame_seen:
            missing = [str(i) for i in self._expected_ids if i not in vis]
            self._fail("marker_lost:" + ",".join(missing))
            return
        self._images.append((t, vis))

    def _anchor_t0(self, t: float) -> None:
        self._latest_s = max(self._latest_s, t)
        if self._t0 is None:
            self._t0 = t
            self.events.append({"t_s": t, "event": "session_start",
                                "expected_duration_s": self.expected_duration_s})

    # ------------------------------------------------------------------ #
    # scheduling / phases
    # ------------------------------------------------------------------ #
    def tick(self, now_s: float) -> None:
        if self.done or self.failed_reason:
            return
        now = float(now_s)
        self._anchor_t0(now)
        if (self._images and now - self._images[-1][0]
                > float(self.pulse_control["max_observation_age_s"])):
            self._fail("image_stream_stale")
            return
        if self._gyro_t and now - self._gyro_t[-1] > 0.02:
            self._fail("imu_stream_stale")
            return
        if self._t0 is not None and \
                now > self._t0 + self.expected_duration_s + self._deadline_margin_s:
            self._abort_active(now)
            self._fail("stage_deadline_exceeded")
            return

        if self.phase == "bias":
            if self._t0 is not None and now - self._t0 >= self._stationary_s:
                if not self._full_frame_seen:
                    return  # keep waiting until the stage deadline
                self._authorize(now)
            return

        if self.phase != "probe":
            return
        self.scheduler.tick(now)
        active = self.scheduler.active
        if self._pulse_was_active and active is None:
            # pulse expired in the physics clock (scheduler recorded last_stop_s)
            if self._pulse_started_s is not None:
                self._on_time_by_joint[self._probe_idx] += (
                    self.scheduler.last_stop_s - self._pulse_started_s)
                self._pulse_started_s = None
            if self._on_time_by_joint[self._probe_idx] > self._max_on_time + 1e-9:
                self._fail(f"on_time_budget_exceeded:joint{self._probe_idx}")
                return
            self._pulses_done += 1
            self._settle_until = self.scheduler.last_stop_s + self._settle_s
            self._next_start_s = self._settle_until
            self.events.append({"t_s": now, "event": "pulse_expired",
                                "joint": self._probe_idx,
                                "stop_s": float(self.scheduler.last_stop_s),
                                "settling_until_s": float(self._settle_until)})
        self._pulse_was_active = active is not None

        if self._pulses_done >= self._pulse_count:
            if self._settle_until is not None and now >= self._settle_until:
                self._finalize_probe(now)
            return

        if active is None and self._next_start_s is not None and now >= self._next_start_s:
            self._issue_pulse(now)

    def _authorize(self, now: float) -> None:
        i0 = int(np.searchsorted(np.asarray(self._gyro_t), self._t0))
        i1 = int(np.searchsorted(np.asarray(self._gyro_t),
                                 self._t0 + self._stationary_s, side="right"))
        if i1 - i0 < 10:
            self._fail("insufficient_bias_samples")
            return
        self._bias = np.mean(np.asarray(self._gyro_w[i0:i1]), axis=0)
        self._motion_authorized = True
        self.phase = "probe"
        self._probe_idx = 0
        self._begin_probe(now)
        self.events.append({"t_s": now, "event": "motion_authorized",
                            "gyro_bias_rad_s": [float(v) for v in self._bias]})

    def _begin_probe(self, now: float) -> None:
        on_time = self._on_time_by_joint[self._probe_idx] + self._pulse_count * self._pulse_s
        if on_time > self._max_on_time + 1e-9:
            self._fail(f"on_time_budget_exceeded:joint{self._probe_idx}")
            return
        self._pulses_done = 0
        self._probe_t0 = None
        self._settle_until = None
        self._next_start_s = now
        self._pulse_was_active = False
        self._probe_path_rad = 0.0

    def _issue_pulse(self, now: float) -> None:
        self._cmd_id += 1
        cmd = self._PulseCommand(
            command_id=self._cmd_id,
            motor=self._probe_idx,
            direction=self._probe_dirs[self._direction_idx] * int(self.direction_signs[self._probe_idx]),
            duration_s=self._pulse_s,
        )
        if not self.scheduler.start(cmd, now):
            reasons = [str(e.get("reason", "")) for e in self.scheduler.events[-1:]]
            self._fail(f"pulse_rejected:joint{self._probe_idx}:{'|'.join(reasons)}")
            return
        if self._probe_t0 is None:
            self._probe_t0 = now
        self._pulse_started_s = now
        self.events.append({"t_s": now, "event": "pulse_start", "joint": self._probe_idx,
                            "direction": int(cmd.direction), "duration_s": self._pulse_s,
                            "command_id": int(cmd.command_id)})

    def _finalize_probe(self, now: float) -> None:
        j = self._probe_idx
        e = self._probe_dirs[self._direction_idx] * int(self.direction_signs[j])
        s = int(self.direction_signs[j])
        t0 = float(self._probe_t0)
        t1 = float(self._settle_until)
        rec = self._integrate_probe(j, e, s, t0, t1)
        if rec is None:
            return  # _integrate_probe already failed the session
        self._probe_records.append(rec)
        self._gyro_q[j] += rec["delta_q_declared_rad"]
        self.events.append({"t_s": now, "event": "probe_complete", "joint": j,
                            "delta_q_declared_rad": rec["delta_q_declared_rad"],
                            "on_time_s": rec["on_time_s"]})
        self._direction_idx += 1
        if self._direction_idx == len(self._probe_dirs):
            self._direction_idx = 0
            self._probe_idx += 1
        if self._probe_idx >= len(self.manifest["joints"]):
            self.phase = "ready"
            self.done = True
            self.events.append({"t_s": now, "event": "collection_done"})
            return
        self._begin_probe(now)

    def _integrate_probe(self, j: int, e: int, s: int, t0: float, t1: float
                         ) -> Optional[Dict[str, Any]]:
        t_arr = np.asarray(self._gyro_t, dtype=float)
        w_arr = np.asarray(self._gyro_w, dtype=float)
        sel = (t_arr >= t0) & (t_arr <= t1)
        if int(np.count_nonzero(sel)) < 3:
            self._fail(f"insufficient_gyro_samples:joint{j}")
            return None
        tw = t_arr[sel]
        ww = w_arr[sel] - self._bias
        motion = np.linalg.norm(ww, axis=1) > self._gyro_gate
        if int(np.count_nonzero(motion)) < 3:
            self._fail(f"insufficient_excitation:joint{j}:no_motion_samples")
            return None
        wm = ww[motion]
        mean_dir = wm.mean(axis=0)
        mean_norm = float(np.linalg.norm(mean_dir))
        if mean_norm < 1e-9:
            self._fail(f"insufficient_excitation:joint{j}:degenerate_axis")
            return None
        # PCA axis via SVD, sign-aligned to the positive mean direction
        _, sv, vt = np.linalg.svd(wm, full_matrices=False)
        u = vt[0]
        if float(np.dot(u, mean_dir)) < 0.0:
            u = -u
        collinearity = float(sv[1] / max(sv[0], 1e-12))
        if collinearity > 0.35:
            self._fail(f"non_single_axis_motion:joint{j}:s2s1={collinearity:.2f}")
            return None

        # sign consistency vs declared polarity (nominal IMU mount + Pinocchio)
        a_pred = self._predicted_axis(j)
        c = float(np.dot(u, e * s * a_pred))
        if c < -0.5:
            self._fail(
                f"direction_sign_mismatch:joint{j}:measured axis opposes declared polarity "
                f"(dot={c:.2f}); set direction_signs[{j}]={-s} and re-run")
            return None
        if c < 0.5:
            self._fail(f"axis_mismatch:joint{j}:dot={c:.2f} vs Pinocchio-predicted IMU axis")
            return None

        theta = cumulative_trapezoid(ww @ u, tw, initial=0.0)
        theta_final = float(theta[-1])
        delta_declared = e * s * theta_final
        excursion = float(np.max(np.abs(
            self._gyro_q[j] - self.reference_q_rad[j] + e * s * theta)))
        if excursion > self._max_excursion + 1e-12:
            self._fail(f"excursion_exceeded:joint{j}={np.rad2deg(abs(delta_declared)):.3f}deg")
            return None
        if abs(delta_declared) < self._min_excitation - 1e-12:
            self._fail(
                f"insufficient_excitation:joint{j}={np.rad2deg(abs(delta_declared)):.3f}deg "
                f"< {np.rad2deg(self._min_excitation):.3f}deg; aborting, not increasing budget")
            return None
        return {
            "joint": j,
            "electrical_direction": int(e),
            "declared_sign": int(s),
            "pulses": int(self._pulse_count),
            "on_time_s": float(self._pulse_count * self._pulse_s),
            "window_s": [t0, t1],
            "delta_q_declared_rad": float(delta_declared),
            "theta_raw_rad": theta_final,
            "excursion_declared_deg": float(np.rad2deg(excursion)),
            "axis_sensor": [float(v) for v in u],
            "predicted_axis_sensor": [float(v) for v in a_pred],
            "axis_dot": c,
            "axis_collinearity_s2s1": collinearity,
            "t_arr": tw,
            "theta_arr": theta,
        }

    def _predicted_axis(self, j: int) -> np.ndarray:
        """Sensor-frame axis of DECLARED-positive joint j at the reference pose
        from the nominal IMU mount and the shared Pinocchio angular Jacobian."""
        if self._kin is None:
            self._kin = Kinematics(self.manifest)
        q_ref = self._gyro_q
        imu = tip_imu(self.manifest)
        R_ls = np.asarray(imu["T_body_sensor"], dtype=float).reshape(4, 4)[:3, :3]
        body = str(imu["body"])
        R_w4 = self._kin.body_pose(q_ref, body)[:3, :3]
        Jw = np.asarray(self._kin.angular_jacobian(q_ref, body), dtype=float).reshape(3, -1)
        a = R_ls.T @ R_w4.T @ Jw[:, j]
        n = float(np.linalg.norm(a))
        if n < 0.5:
            self._fail(f"imu_axis_degenerate:joint{j}:|axis|={n:.2f}")
            return np.zeros(3)
        return a / n

    def _abort_active(self, now: float) -> None:
        if self.scheduler.active is not None:
            self.scheduler.stop(now, "calibration_abort")

    def _fail(self, reason: str) -> None:
        if self.failed_reason:
            return
        if self.scheduler.active is not None and self._pulse_started_s is not None:
            self._on_time_by_joint[self._probe_idx] += self._latest_s - self._pulse_started_s
            self._pulse_started_s = None
        self._abort_active(self._latest_s)
        self.failed_reason = str(reason)
        self.phase = "failed"
        self.events.append({"t_s": self._gyro_t[-1] if self._gyro_t else None,
                            "event": "failed", "reason": self.failed_reason})

    # ------------------------------------------------------------------ #
    # image labels (IMU relative angles + declared reference; never qpos)
    # ------------------------------------------------------------------ #
    def _label_q(self, t: float) -> np.ndarray:
        q = self.reference_q_rad.copy()
        for rec in self._probe_records:
            theta = float(np.interp(t, rec["t_arr"], rec["theta_arr"]))
            q[rec["joint"]] += rec["electrical_direction"] * rec["declared_sign"] * theta
        return q

    # ------------------------------------------------------------------ #
    # results
    # ------------------------------------------------------------------ #
    def result(self) -> Dict[str, Any]:
        """Fitted profile dict.  Raises RuntimeError on any failure."""
        if self.failed_reason:
            raise RuntimeError(f"calibration failed: {self.failed_reason}")
        if not self.done:
            raise RuntimeError("calibration session not done; cannot produce a profile")
        if self._result is None:
            try:
                self._result = self._fit()
            except Exception as exc:  # noqa: BLE001 - surfaced honestly
                reason = (str(exc) if isinstance(exc, RuntimeError)
                          else f"fit_error:{type(exc).__name__}:{exc}")
                self._fail(reason)
                raise RuntimeError(f"calibration failed: {self.failed_reason}") from exc
        return copy.deepcopy(self._result)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "schema": "finger-calibration-session-1",
            "phase": self.phase,
            "done": self.done,
            "failed_reason": self.failed_reason,
            "motion_authorized": self._motion_authorized,
            "full_marker_frame_seen": self._full_frame_seen,
            "expected_duration_s": self.expected_duration_s,
            "reference_q_rad": [float(v) for v in self.reference_q_rad],
            "direction_signs": [int(v) for v in self.direction_signs],
            "config": self.config,
            "gyro_bias_rad_s": None if self._bias is None else [float(v) for v in self._bias],
            "n_imu_samples": len(self._gyro_t),
            "n_images": len(self._images),
            "per_joint_on_time_s": self._on_time_by_joint.tolist(),
            "pulses_issued": sum(r["pulses"] for r in self._probe_records),
            "probe_records": [
                {k: v for k, v in r.items() if k not in ("t_arr", "theta_arr")}
                for r in self._probe_records
            ],
            "events": self.events,
        }

    # ------------------------------------------------------------------ #
    # joint fit: camera extrinsics + marker 1..4 mount corrections
    # ------------------------------------------------------------------ #
    def _fit(self) -> Dict[str, Any]:
        frames = [(t, vis) for t, vis in self._images
                  if all(mid in vis for mid in self._expected_ids)]
        if len(frames) < 5:
            raise RuntimeError(f"fit_error:only {len(frames)} full-observation frames")

        # --- Pinocchio FK precompute, once per unique IMU-derived label -----
        kin = Kinematics(self.manifest)
        poses_cache: Dict[Tuple[float, ...], Dict[str, np.ndarray]] = {}

        def body_poses(q: np.ndarray) -> Dict[str, np.ndarray]:
            key = tuple(np.round(q, 12).tolist())
            if key not in poses_cache:
                poses_cache[key] = {
                    str(m["body"]): np.asarray(kin.body_pose(q, str(m["body"])), dtype=float)
                    for m in self._markers
                }
            return poses_cache[key]

        corners = {int(m["id"]): np.asarray(m["corners_marker_m"], dtype=float).reshape(4, 3)
                   for m in self._markers}
        T_bm_nom = {int(m["id"]): _as_T(m["T_body_marker"], "T_body_marker")
                    for m in self._markers}

        frame_data: List[Dict[str, Any]] = []
        for t, vis in frames:
            q = self._label_q(t)
            poses = body_poses(q)
            X_nom, obs, marker_poses = [], [], []
            for mid in self._expected_ids:
                T_wm = poses[str(self._marker_by_id[mid]["body"])] @ T_bm_nom[mid]
                marker_poses.append(T_wm)
                X_nom.append((T_wm[:3, :3] @ corners[mid].T + T_wm[:3, 3:4]).T)
                obs.append(vis[mid])
            frame_data.append({"t": t, "q": q, "X_nom": np.asarray(X_nom),
                               "T_wm_nom": np.asarray(marker_poses),
                               "obs": np.asarray(obs, dtype=float).reshape(-1, 2)})
        n_pix = len(frame_data) * len(self._expected_ids) * 8

        # --- camera seed: ID0 PnP on raw pixels (fixed anchor) --------------
        T_c_w0 = self._seed_camera(frame_data, body_poses)

        # --- parameters: [cam rot3, cam t3, (rot3, t3) per marker 1..4] ----
        nm = 4
        x_scale = np.array([_PRIOR_SIGMA["cam_rot_rad"]] * 3 + [_PRIOR_SIGMA["cam_t_m"]] * 3
                           + ([_PRIOR_SIGMA["marker_rot_rad"]] * 3
                              + [_PRIOR_SIGMA["marker_t_m"]] * 3) * nm)
        lo = np.array([-_BOUNDS_CAM[0]] * 3 + [-_BOUNDS_CAM[1]] * 3
                      + ([-_BOUNDS_MARKER[0]] * 3 + [-_BOUNDS_MARKER[1]] * 3) * nm)
        hi = -lo
        prior_sigma = np.concatenate([
            np.array([_PRIOR_SIGMA["cam_rot_rad"]] * 3 + [_PRIOR_SIGMA["cam_t_m"]] * 3),
            np.tile(np.array([_PRIOR_SIGMA["marker_rot_rad"]] * 3
                              + [_PRIOR_SIGMA["marker_t_m"]] * 3), nm),
        ])

        def split(x: np.ndarray):
            e_cam = _se3_exp(x[:6])
            e_mk = [(_se3_exp(x[6 + 6 * k: 12 + 6 * k])) for k in range(nm)]
            return e_cam, e_mk

        def pixel_residuals(x: np.ndarray) -> np.ndarray:
            e_cam, e_mk = split(x)
            T_c_w = e_cam @ T_c_w0
            rvec, _ = cv2.Rodrigues(T_c_w[:3, :3])
            tvec = T_c_w[:3, 3]
            parts = []
            for f in frame_data:
                X = [f["X_nom"][0]]  # ID0 anchor: no fitted correction
                for k in range(nm):
                    E = e_mk[k]
                    local_points = (E[:3, :3] @ corners[k + 1].T + E[:3, 3:4])
                    T_wm_nom = f["T_wm_nom"][k + 1]
                    Xk = (T_wm_nom[:3, :3] @ local_points + T_wm_nom[:3, 3:4]).T
                    X.append(Xk)
                Xc = np.asarray(X).reshape(-1, 3)
                uv, _ = cv2.projectPoints(Xc, rvec, tvec, self._K, self._dist)
                parts.append(((f["obs"] - uv.reshape(-1, 2)) / self._pixel_sigma).ravel())
            return np.concatenate(parts)

        def residuals(x: np.ndarray) -> np.ndarray:
            pix = pixel_residuals(x)
            prior = _PRIOR_WEIGHT * x / prior_sigma
            return np.concatenate([pix, prior])

        x0 = np.zeros(6 + 6 * nm)
        res0 = pixel_residuals(x0)
        rmse0 = float(np.sqrt(np.mean(res0**2)) * self._pixel_sigma)
        sol = least_squares(residuals, x0, bounds=(lo, hi), method="trf",
                            x_scale=x_scale, loss="soft_l1", f_scale=1.0,
                            max_nfev=self._fit_max_nfev)
        pix = pixel_residuals(sol.x)
        rmse1 = float(np.sqrt(np.mean(pix**2)) * self._pixel_sigma)

        # honesty gates: optimizer success, improvement, pixel-row observability
        if not sol.success:
            raise RuntimeError(f"fit_error:optimizer:{sol.message}")
        if not (rmse1 < rmse0):
            raise RuntimeError(f"fit_error:no_improvement:{rmse0:.2f}px->{rmse1:.2f}px")
        if rmse1 > self._fit_max_rmse_px:
            raise RuntimeError(f"fit_error:bad_fit_rmse:{rmse1:.2f}px>"
                               f"{self._fit_max_rmse_px:.2f}px")
        jac_pix = np.asarray(sol.jac, dtype=float)[:n_pix] * x_scale[None, :]
        sv = np.linalg.svd(jac_pix, compute_uv=False)
        sv_min, sv_max = float(sv[-1]), float(sv[0])
        cond = sv_max / max(sv_min, 1e-300)
        if sv_min < 1e-9 or cond > 1e8:
            raise RuntimeError(f"fit_error:unobservable_fit:sv_min={sv_min:.3g}cond={cond:.3g}")

        e_cam, e_mk = split(sol.x)
        T_c_w = e_cam @ T_c_w0
        cam_rot_delta = Rotation.from_matrix(e_cam[:3, :3]).as_rotvec()
        fitted_markers: Dict[str, Any] = {}
        for k, mid in enumerate(range(1, 5)):
            T = T_bm_nom[mid] @ e_mk[k]
            d_rot = Rotation.from_matrix(e_mk[k][:3, :3]).as_rotvec()
            fitted_markers[str(mid)] = {
                "T_body_marker": T.tolist(),
                "delta_translation_marker_frame_m": [float(v) for v in e_mk[k][:3, 3]],
                "delta_rotation_deg": [float(v) for v in np.rad2deg(d_rot)],
            }

        probes = [{k: v for k, v in r.items() if k not in ("t_arr", "theta_arr")}
                  for r in self._probe_records]
        sv_sorted = np.sort(sv)[::-1]
        n_weak = int(np.count_nonzero(sv < 1e-3 * sv_sorted[0]))
        return {
            "schema": PROFILE_SCHEMA,
            "model_binding": {
                **_profile_binding(self.manifest),
                "manifest_sourcehash_informational": self.manifest.get("sourcehash"),
            },
            "marker_dictionary": str(self.manifest["marker_dictionary"]),
            "marker_ids": [int(i) for i in self._expected_ids],
            "marker_sizes_m": {str(int(m["id"])): float(m["marker_size_m"])
                               for m in self._markers},
            "reference_q_rad": [float(v) for v in self.reference_q_rad],
            "reference_source": "user_declared",
            "reference_verified": False,
            "absolute_zero_uncertainty": None,
            "reference_note": ("joint reference is the user-declared prepared pose; the profile "
                               "does NOT claim calibrated absolute joint zeros.  An absolute "
                               "reference error can be absorbed by marker about-axis corrections "
                               "while reprojection RMSE stays good, so absolute zero accuracy "
                               "requires independent holdout verification."),
            "direction_signs": [int(v) for v in self.direction_signs],
            "gyro_bias_rad_s": [float(v) for v in self._bias],
            "session_camera_from_world": T_c_w.tolist(),
            "fitted_markers": fitted_markers,
            "quality": {
                "reprojection_rmse_px_before": rmse0,
                "reprojection_rmse_px_after": rmse1,
                "n_images": len(frame_data),
                "n_pixel_residuals": n_pix,
                "optimizer_status": str(sol.message),
                "optimizer_cost": float(sol.cost),
                "nfev": int(sol.nfev),
                "observability": ("pixel-measurement Jacobian rows only (priors excluded); "
                                  "parameters x-scaled by rotation/translation priors"),
                "sv_min_pixel_jac": sv_min,
                "sv_max_pixel_jac": sv_max,
                "condition_number_pixel_jac": float(cond),
                "sv_pixel_jac_largest6": [float(v) for v in sv_sorted[:6]],
                "sv_pixel_jac_smallest6": [float(v) for v in sv_sorted[-6:]],
                "n_weakly_observed_dimensions": n_weak,
                "prior_dominance_risk": (
                    "small-angle probes leave weak depth/tilt dimensions; dimensions whose "
                    "pixel-Jacobian singular values are tiny may be dominated by the reported "
                    "CAD priors rather than by measurement.  Independent holdout verification "
                    "of the fitted mounts is required; weak dimensions are NOT frozen and the "
                    "rank gate above is computed on measurement rows only."),
                "prior": {"weight": _PRIOR_WEIGHT, "sigma_rot_rad": {
                    "camera": _PRIOR_SIGMA["cam_rot_rad"],
                    "marker": _PRIOR_SIGMA["marker_rot_rad"]},
                    "sigma_t_m": {"camera": _PRIOR_SIGMA["cam_t_m"],
                                  "marker": _PRIOR_SIGMA["marker_t_m"]}},
                "loss": "soft_l1(f_scale=1.0)",
                "camera_correction_camera_frame": {
                    "translation_m": [float(v) for v in e_cam[:3, 3]],
                    "rotation_deg": [float(v) for v in np.rad2deg(cam_rot_delta)],
                },
            },
            "budget": {
                "max_on_time_per_joint_s": self._max_on_time,
                "max_excursion_deg": float(self.config["max_excursion_deg"]),
                "min_excitation_deg": float(self.config["min_excitation_deg"]),
                "per_joint_on_time_s": {
                    str(j): float(t) for j, t in enumerate(self._on_time_by_joint)},
            },
            "probes": probes,
            "assumptions": [
                "worm-drive hold: only the probed joint moves during each probe",
                "gyro bias from the declared stationary window before any pulse",
                "ID0 fixed board is the world anchor; its transform is known and not fitted",
                "camera intrinsics K are known calibrated input, not estimated here",
                "joint angles are IMU-integrated relative to the user-declared reference pose; "
                "no simulator qpos is used as label or clamp",
                "motor polarity is the declared direction_signs; per-probe axis sign was "
                "checked against the nominal IMU mount + Pinocchio Jacobian",
                "reference pose is user-declared and verified=false; absolute joint zeros "
                "are not calibrated by this profile",
                "micro motion does not certify physical collision safety",
            ],
        }

    def _seed_camera(self, frame_data: List[Dict[str, Any]],
                     body_poses) -> np.ndarray:
        """world->camera seed from ID0 PnP on raw pixels (best-reprojection frame)."""
        m0 = self._marker_by_id[0]
        obj0 = np.asarray(m0["corners_marker_m"], dtype=float).reshape(4, 1, 3)
        best: Optional[np.ndarray] = None
        best_err = np.inf
        for f in frame_data:
            T_w_m0 = body_poses(f["q"])[str(m0["body"])] @ _as_T(m0["T_body_marker"], "T0")
            ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                obj0, f["obs"][:4].reshape(4, 1, 2), self._K, self._dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            for r, t, err in zip(rvecs, tvecs, np.asarray(errs, dtype=float).reshape(-1)):
                R_cm, _ = cv2.Rodrigues(np.asarray(r, dtype=float).reshape(3))
                X_c = R_cm @ obj0.reshape(4, 3).T + np.asarray(t, dtype=float).reshape(3, 1)
                if not np.all(X_c[2, :] > 1e-6):
                    continue
                if float(err) < best_err:
                    best_err = float(err)
                    T_c_m = np.eye(4)
                    T_c_m[:3, :3] = R_cm
                    T_c_m[:3, 3] = np.asarray(t, dtype=float).reshape(3)
                    best = T_c_m @ _invert(T_w_m0)
        if best is None:
            raise RuntimeError("fit_error:board_pnp_failed:no valid ID0 PnP solution")
        return best
