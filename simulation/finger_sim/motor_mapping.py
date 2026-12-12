"""Automatic discovery of electrical channel -> logical joint mapping and polarity.

Probes each raw motor channel with short pulses and matches settled AprilTag corner
displacements against Pinocchio-projected candidate joint motions.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .control import PulseCommand, PulseScheduler
from .calibration import tip_imu
from .estimation import _invert
from .marker_detection import ArucoDetector
from .kinematics import Kinematics

__all__ = ["MotorMapping", "MotorIdentificationSession", "PROFILE_SCHEMA"]

PROFILE_SCHEMA = "finger-motor-mapping-1"
_SESSION_SCHEMA = "finger-motor-mapping-session-1"

_N = 4
_MOVING_IDS = (1, 2, 3) + (4,)  # markers on link1..link4; ID0 is the static board

# scene['motor_identification'] defaults (contract); parent tunes from evidence
_IDENT_DEFAULTS: Dict[str, float] = {
    "stationary_s": 0.3,
    "pulse_s": 0.012,
    "pulse_count": 3,
    "settle_s": 0.12,
    "max_excursion_deg": 1.5,
    "min_excitation_deg": 0.3,
    "max_on_time_per_channel_s": 0.10,
    "required_good_frames": 3,
    "max_fit_rmse_px": 0.25,
    "min_candidate_margin_px": 0.06,
}
_INT_KEYS = ("pulse_count", "required_good_frames")
_DESCRIPTIVE_KEYS = ("note",)  # accepted, ignored, never numeric-converted

# core-owned concrete thresholds (documented in the module docstring)
_GYRO_MAX_AGE_S = 0.020          # strict gyro freshness (contract)
_MIN_BIAS_SAMPLES = 10
_FIT_NOM_RAD = 0.02              # scalar-fit linearisation angle (~1.15 deg)
_BASELINE_SPREAD_PX = 0.5        # baseline frames must agree per corner
_BOARD_DRIFT_PX = 0.5            # ID0 corner drift => camera/base motion
_MIN_LEG_FRAMES = 2              # settled frames per measurement window
_PNP_RMSE_THRESH_PX = 2.0        # matches PoseEstimator acceptance
_PNP_AMBIGUITY_TOL_PX = 0.75     # planar two-fold tie (no temporal prior here)
_COUPLED_SECONDARY_RAD = float(np.deg2rad(0.30))
_COUPLED_IMPROVEMENT_PX = 0.06
_RETURN_RATIO_RANGE = (0.5, 2.0)  # |return angle| / |outgoing angle|
_DEADLINE_MARGIN_S = 0.5

_LEGS = ("plus", "minus")


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _index4(values: Any, name: str) -> np.ndarray:
    """Exact 4-way permutation of 0..3; rejects bool/fractional/NaN/str."""
    if values is None or isinstance(values, (str, bytes, bool, dict)):
        raise ValueError(f"{name} must be a 4-entry permutation of 0..3")
    raw = values.tolist() if isinstance(values, np.ndarray) else list(values)
    if len(raw) != _N:
        raise ValueError(f"{name} must hold exactly 4 entries, got {len(raw)}")
    out = np.empty(_N, dtype=int)
    for i, v in enumerate(raw):
        if isinstance(v, (bool, np.bool_)):
            raise ValueError(f"{name}[{i}] must be an integer index, got bool")
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{name}[{i}] must be an integer index, got {v!r}") from None
        if not math.isfinite(f) or f != int(f):
            raise ValueError(f"{name}[{i}] must be an integer index, got {v!r}")
        out[i] = int(f)
    if sorted(out.tolist()) != [0, 1, 2, 3]:
        raise ValueError(f"{name} must be a permutation of 0..3, got {out.tolist()}")
    return out


def _signs4(values: Any, name: str) -> np.ndarray:
    """Four entries of exactly +1/-1; rejects bool/fractional/NaN."""
    if values is None or isinstance(values, (str, bytes, bool, dict)):
        raise ValueError(f"{name} must hold 4 entries of +1/-1")
    raw = values.tolist() if isinstance(values, np.ndarray) else list(values)
    if len(raw) != _N:
        raise ValueError(f"{name} must hold exactly 4 entries, got {len(raw)}")
    out = np.empty(_N, dtype=int)
    for i, v in enumerate(raw):
        if isinstance(v, (bool, np.bool_)):
            raise ValueError(f"{name}[{i}] must be +1 or -1, got bool")
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{name}[{i}] must be +1 or -1, got {v!r}") from None
        if not math.isfinite(f) or f not in (1.0, -1.0):
            raise ValueError(f"{name}[{i}] must be +1 or -1, got {v!r}")
        out[i] = int(f)
    return out


def _manifest_joint_names(manifest: Dict[str, Any]) -> List[str]:
    if not isinstance(manifest, dict) or not isinstance(manifest.get("joints"), list):
        raise ValueError("manifest must be a dict with a 'joints' list")
    joints = manifest["joints"]
    if len(joints) != _N:
        raise ValueError(f"expected 4 manifest joints, got {len(joints)}")
    names = []
    for i, j in enumerate(joints):
        if not isinstance(j, dict) or "name" not in j or "range_rad" not in j:
            raise ValueError(f"manifest joints[{i}] lacks 'name'/'range_rad'")
        names.append(str(j["name"]))
    return names


def _finite_vec(values: Any, n: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != n or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be {n} finite numbers, got {values!r}")
    return arr


def _num(cfg: Dict[str, Any], key: str, positive: bool) -> float:
    v = cfg[key]
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"motor_identification.{key} must be a number, got {v!r}")
    f = float(v)
    if not math.isfinite(f) or (positive and f <= 0.0):
        raise ValueError(f"motor_identification.{key} must be "
                         f"{'positive' if positive else 'finite'}, got {v!r}")
    return f


# ---------------------------------------------------------------------------
# MotorMapping
# ---------------------------------------------------------------------------
class MotorMapping:
    """Validated learned electrical-channel mapping (see module docstring)."""

    def __init__(self, joint_to_channel: Sequence[int] = (0, 1, 2, 3),
                 direction_signs: Sequence[int] = (1, 1, 1, 1)):
        self.joint_to_channel = _index4(joint_to_channel, "joint_to_channel")
        self.direction_signs = _signs4(direction_signs, "direction_signs")

    def route_joint_drives(self, values4: Sequence[float]) -> np.ndarray:
        """Logical-slot electrical-signed values -> raw channel vector.

        Permutation ONLY: ``out[joint_to_channel[j]] = values[j]``.  Signs are
        already carried by the logical-slot values (PulseController applied
        ``direction_signs``); they are never multiplied again here.
        """
        v = np.asarray(values4, dtype=float).reshape(-1)
        if v.shape != (_N,) or not np.all(np.isfinite(v)):
            raise ValueError("values4 must be 4 finite electrical-signed drives")
        out = np.zeros(_N, dtype=float)
        out[self.joint_to_channel] = v
        return out

    def apply_scene(self, scene: Dict[str, Any]) -> Dict[str, Any]:
        """Independent deep copy of ``scene`` with learned signs installed."""
        if not isinstance(scene, dict):
            raise ValueError("apply_scene expects the full scene dict")
        pc = scene.get("pulse_control")
        if not isinstance(pc, dict) or "direction_signs" not in pc:
            raise ValueError("scene['pulse_control']['direction_signs'] is required")
        out = copy.deepcopy(scene)
        out["pulse_control"]["direction_signs"] = [int(s) for s in self.direction_signs]
        return out

    @classmethod
    def from_profile(cls, profile: Dict[str, Any], manifest: Dict[str, Any]) -> "MotorMapping":
        """Validate a saved ``finger-motor-mapping-1`` profile and load it.

        Rejects (ValueError) wrong schema, wrong joint_names order, invalid
        permutation/signs, missing/non-finite reference, and any PARTIAL or
        FAILED identification (quality.verified not exactly True, incomplete
        per-channel evidence, or evidence inconsistent with the permutation).
        """
        if not isinstance(profile, dict):
            raise ValueError("motor mapping profile must be a dict")
        if profile.get("schema") != PROFILE_SCHEMA:
            raise ValueError(
                f"profile schema must be '{PROFILE_SCHEMA}', got {profile.get('schema')!r}")
        names = _manifest_joint_names(manifest)
        jn = profile.get("joint_names")
        if not isinstance(jn, list) or [str(x) for x in jn] != names:
            raise ValueError(f"profile joint_names {jn!r} do not match manifest order {names}")
        j2c = _index4(profile.get("joint_to_channel"), "profile joint_to_channel")
        signs = _signs4(profile.get("direction_signs"), "profile direction_signs")
        _finite_vec(profile.get("reference_q_rad"), _N, "profile reference_q_rad")

        quality = profile.get("quality")
        if not isinstance(quality, dict) or quality.get("verified") is not True:
            raise ValueError("profile quality.verified is not True: partial or failed "
                             "identification profiles are never loadable")
        per = quality.get("per_channel")
        if not isinstance(per, dict):
            raise ValueError("profile quality.per_channel evidence is missing")
        assigned = []
        for c in range(_N):
            entry = per.get(str(c))
            if not isinstance(entry, dict):
                raise ValueError(f"profile quality.per_channel['{c}'] evidence is missing")
            aj = entry.get("assigned_joint")
            if isinstance(aj, bool) or not isinstance(aj, (int, np.integer)) \
                    or not 0 <= int(aj) < _N:
                raise ValueError(f"per_channel['{c}'].assigned_joint invalid: {aj!r}")
            if int(j2c[int(aj)]) != c:
                raise ValueError("per_channel evidence contradicts joint_to_channel: "
                                 f"channel {c} evidence says joint {int(aj)}")
            assigned.append(int(aj))
        if len(set(assigned)) != _N:
            raise ValueError("per_channel evidence is not a bijection")
        return cls(j2c, signs)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"MotorMapping(joint_to_channel={self.joint_to_channel.tolist()}, "
                f"direction_signs={self.direction_signs.tolist()})")


# ---------------------------------------------------------------------------
# MotorIdentificationSession
# ---------------------------------------------------------------------------
class MotorIdentificationSession:
    """Bounded raw-channel identification from pixels + gyro only.

    Feeding pattern (identical to ``CalibrationSession``): the runner owns the
    physics loop -- ``tick(data.time)`` every step, ``observe_imu(imu_packets,
    t)`` every step (runner-built per-IMU dict; this session's guards consume
    only the ``imu_j4`` tip packet), ``observe_image(bgr, t)`` at the camera
    rate, and writes
    ``session.scheduler.directions * drive_torque`` to the RAW channel slots.
    Scheduler ``motor`` indices are RAW electrical channels 0..3; directions
    are electrical (+1/-1); ``direction_signs`` are UNKNOWN and never applied.
    The session never sees MjData, qpos, actuators, or manifest camera truth.

    Phases: ``bias`` (stationary bias + distinct healthy full-ID baseline
    frames + ID0 pixel PnP camera pose), ``probe`` (per raw channel:
    +pulse_count electrical pulses, settle each, settled measurement window,
    then -pulse_count return pulses likewise), ``ready`` (``done``;
    bijection + signs verified, ``result()`` returns the profile), ``failed``
    (latched; ``abort`` lands here too).
    """

    def __init__(self, manifest: Dict[str, Any], full_scene: Dict[str, Any],
                 reference_q_rad: Sequence[float]):
        if not isinstance(manifest, dict):
            raise ValueError("manifest must be a dict")
        if not isinstance(full_scene, dict) or not isinstance(full_scene.get("pulse_control"), dict):
            raise ValueError("full_scene must be the scene dict containing 'pulse_control'")
        pc = full_scene["pulse_control"]
        for key in ("min_pulse_s", "max_pulse_s", "max_observation_age_s"):
            if key not in pc:
                raise ValueError(f"scene_config.pulse_control is missing '{key}'")

        # --- identification config: defaults + validated overrides ---------
        # Descriptive metadata keys (matching every other scene section) are
        # accepted and ignored; all other unknown keys are still rejected.
        user = full_scene.get("motor_identification")
        cfg = dict(_IDENT_DEFAULTS)
        if user is not None:
            if not isinstance(user, dict):
                raise ValueError("scene['motor_identification'] must be a dict when present")
            unknown = sorted(set(user) - set(_IDENT_DEFAULTS) - set(_DESCRIPTIVE_KEYS))
            if unknown:
                raise ValueError(f"unknown motor_identification keys: {unknown}")
            for k in _DESCRIPTIVE_KEYS:
                if k in user and not isinstance(user[k], str):
                    raise ValueError(f"motor_identification.{k} must be a "
                                     f"descriptive string, got {user[k]!r}")
            cfg.update(user)
        self.config = {}
        for k in _IDENT_DEFAULTS:
            if k in _INT_KEYS:
                f = _num(cfg, k, True)
                if f != int(f):
                    raise ValueError(f"motor_identification.{k} must be a whole "
                                     f"number, got {cfg[k]!r}")
                self.config[k] = int(f)
            elif k == "settle_s":
                self.config[k] = _num(cfg, k, False)  # 0 allowed
            else:
                self.config[k] = _num(cfg, k, True)
        c = self.config
        self._stationary_s = c["stationary_s"]
        self._pulse_s = c["pulse_s"]
        self._pulse_count = c["pulse_count"]
        self._settle_s = c["settle_s"]
        self._max_excursion = float(np.deg2rad(c["max_excursion_deg"]))
        self._min_excitation = float(np.deg2rad(c["min_excitation_deg"]))
        self._max_on_time = c["max_on_time_per_channel_s"]
        self._required_frames = c["required_good_frames"]
        self._max_fit_rmse_px = c["max_fit_rmse_px"]
        self._min_margin_px = c["min_candidate_margin_px"]
        if not (self._min_excitation < self._max_excursion):
            raise ValueError("min_excitation_deg must be < max_excursion_deg")
        if self._pulse_s < float(pc["min_pulse_s"]) - 1e-12 or \
                self._pulse_s > float(pc["max_pulse_s"]) + 1e-12:
            raise ValueError(f"motor_identification pulse_s={self._pulse_s} outside "
                             f"pulse_control bounds [{pc['min_pulse_s']}, {pc['max_pulse_s']}]")
        if self._max_on_time + 1e-12 < 2 * self._pulse_count * self._pulse_s:
            raise ValueError("max_on_time_per_channel_s below the required "
                             "2*pulse_count*pulse_s energised time; config is infeasible")

        # --- reference pose: declared, finite, double-sided margin ---------
        self.reference_q_rad = _finite_vec(reference_q_rad, _N, "reference_q_rad")
        ranges = np.asarray([j["range_rad"] for j in manifest["joints"]], dtype=float)
        if np.any(self.reference_q_rad - self._max_excursion < ranges[:, 0]) or \
                np.any(self.reference_q_rad + self._max_excursion > ranges[:, 1]):
            raise ValueError("reference pose lacks the double-sided exploration margin "
                             "of max_excursion_deg inside the manifest joint ranges")

        # --- perception plumbing (estimator-owned patterns) ----------------
        cam = manifest["camera"]
        self._K = np.asarray(cam["K"], dtype=float).reshape(3, 3)
        self._dist = np.asarray(cam.get("distortion", np.zeros(5)), dtype=float).reshape(-1)
        self._markers = list(manifest["markers"])
        self._marker_by_id = {int(m["id"]): m for m in self._markers}
        self._expected_ids = sorted(self._marker_by_id)
        if self._expected_ids != [0, 1, 2, 3, 4]:
            raise ValueError("manifest must carry marker ids 0..4")
        self._T_bm = {mid: np.asarray(self._marker_by_id[mid]["T_body_marker"],
                                      dtype=float).reshape(4, 4) for mid in self._expected_ids}
        self._corners_m = {mid: np.asarray(self._marker_by_id[mid]["corners_marker_m"],
                                           dtype=float).reshape(4, 3)
                           for mid in self._expected_ids}
        self._aruco = ArucoDetector(str(manifest["marker_dictionary"]))
        self._joint_names = _manifest_joint_names(manifest)
        self.kin = Kinematics(manifest)
        self._gyro_gate = max(
            6.0 * float(tip_imu(manifest)["gyro_noise_std_rad_s"]), 0.02)

        # --- pulse scheduler in RAW electrical channel slots ----------------
        self.scheduler = PulseScheduler(pc)
        self.expected_duration_s = (
            self._stationary_s
            + _N * 2 * self._pulse_count * (self._pulse_s + self._settle_s)
            + self._settle_s)

        # --- state ----------------------------------------------------------
        self.phase = "bias"
        self.done = False
        self.failed_reason: Optional[str] = None
        self.events: List[Dict[str, Any]] = []
        self._max_obs_age = float(pc["max_observation_age_s"])
        self._t0: Optional[float] = None
        self._latest_s = 0.0
        self._gyro_t: List[float] = []
        self._gyro_w: List[np.ndarray] = []
        self._frames: List[Tuple[float, Dict[int, np.ndarray]]] = []
        self._full_frame_seen = False
        self._baseline_frames: List[Tuple[float, Dict[int, np.ndarray]]] = []
        self._baseline_flat: Optional[np.ndarray] = None
        self._baseline_mean: Optional[Dict[int, np.ndarray]] = None
        self._bias: Optional[np.ndarray] = None
        self._rvec = self._tvec = None
        self._pnp_rmse_px: Optional[float] = None
        self._ref_uv: Optional[np.ndarray] = None
        self._world_cache: Dict[Tuple[float, ...], np.ndarray] = {}
        self._channel = 0
        self._leg = 0
        self._pulses_done = 0
        self._pulse_started_s: Optional[float] = None
        self._pulse_was_active = False
        self._settle_until: Optional[float] = None
        self._next_start_s: Optional[float] = None
        self._leg_window_start: Optional[float] = None
        self._leg_path = [0.0, 0.0]
        self._disp_plus: Optional[np.ndarray] = None
        self._on_time = np.zeros(_N)
        self._pulses_issued = 0
        self._cmd_id = 0
        self._channel_evidence: List[Optional[Dict[str, Any]]] = [None] * _N
        self._probes: List[Dict[str, Any]] = []
        self._joint_to_channel: Optional[np.ndarray] = None
        self._learned_signs: Optional[np.ndarray] = None
        self._n_imu = 0
        self._n_images = 0
        self._result: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ #
    # inputs
    # ------------------------------------------------------------------ #
    def observe_imu(self, imu_measurements: Dict[str, Dict[str, Any]],
                    timestamp_s: Optional[float] = None) -> None:
        """Consume the multi-IMU packet dict; guards use ONLY ``imu_j4``.

        The tip packet is selected explicitly by name (bias, excursion and
        return-motion guards keep the exact budgets of the tip-sensor
        design).  A missing tip packet records no sample; if the tip stream
        stays absent, the tick() freshness check fails the session.  A tip
        packet with a non-finite vector or a regressed stamp FAILS the
        session: a wrong packet must not poison the guards.
        """
        if self.done or self.failed_reason:
            return
        packet = (imu_measurements or {}).get("imu_j4")
        if not isinstance(packet, dict):
            return  # no tip sample this step; tick() staleness guards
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
        self._anchor(t)
        self._gyro_t.append(t)
        self._gyro_w.append(w)
        self._n_imu += 1
        if self.phase == "probe" and self._bias is not None and len(self._gyro_t) > 1:
            dt = t - self._gyro_t[-2]
            speed = float(np.linalg.norm(w - self._bias))
            if speed > self._gyro_gate and dt > 0.0:
                self._leg_path[self._leg] += speed * dt
                if self._leg_path[self._leg] > self._max_excursion + 1e-12:
                    self._fail("excursion_exceeded:channel%d=%.3fdeg"
                               % (self._channel,
                                  np.rad2deg(self._leg_path[self._leg])))

    def observe_image(self, image_bgr: Optional[np.ndarray], timestamp_s: float) -> None:
        """Rendered BGR frame on the absolute clock (detection runs here)."""
        if self.done or self.failed_reason:
            return
        t = float(timestamp_s)
        if self._frames and t <= self._frames[-1][0]:
            self._fail(f"nonmonotonic_image:t={t:.6f}")
            return
        self._anchor(t)
        # Raw detection (single detectMarkers call, existing subpixel refinement
        # config): duplicate REQUIRED ids are ambiguous input and cancel the
        # session immediately instead of silently collapsing to one corner set.
        corners_raw, ids_raw, _ = ((None, None, None) if image_bgr is None
                                   else self._aruco._detector.detectMarkers(image_bgr))
        det: Dict[int, np.ndarray] = {}
        dup: List[int] = []
        if ids_raw is not None:
            for c, i in zip(corners_raw, np.asarray(ids_raw).reshape(-1)):
                mid = int(i)
                if mid not in self._marker_by_id:
                    continue
                if mid in det:
                    if mid not in dup:
                        dup.append(mid)
                    continue
                det[mid] = np.asarray(c, dtype=float).reshape(4, 2)
        if dup:
            self._fail("duplicate_marker_id:ids=" + ",".join(str(i) for i in sorted(dup)))
            return
        vis = {i: c for i, c in det.items() if np.all(np.isfinite(c))}
        full = all(mid in vis for mid in self._expected_ids)
        if full:
            self._full_frame_seen = True
            if self._baseline_mean is not None:
                drift = float(np.max(np.linalg.norm(
                    vis[0] - self._baseline_mean[0], axis=1)))
                if drift > _BOARD_DRIFT_PX:
                    self._fail(f"camera_or_base_motion:id0_drift={drift:.3f}px")
                    return
            if self.phase == "bias":
                self._baseline_frames.append((t, vis))
        elif self._full_frame_seen:
            missing = ",".join(str(i) for i in self._expected_ids if i not in vis)
            self._fail(f"marker_lost:ids={missing}")
            return
        self._frames.append((t, vis))
        self._n_images += 1

    def tick(self, now_s: float) -> None:
        """Advance the stage state machine on the absolute physics clock."""
        if self.done or self.failed_reason:
            return
        now = float(now_s)
        self._anchor(now)
        if self._frames and now - self._frames[-1][0] > self._max_obs_age:
            self._fail("image_stream_stale")
            return
        if self._gyro_t and now - self._gyro_t[-1] > _GYRO_MAX_AGE_S:
            self._fail("imu_stream_stale")
            return
        if self._t0 is not None and \
                now > self._t0 + self.expected_duration_s + _DEADLINE_MARGIN_S:
            self._abort_active(now)
            self._fail("stage_deadline_exceeded")
            return

        if self.phase == "bias":
            if self._t0 is not None and now - self._t0 >= self._stationary_s:
                if len(self._baseline_frames) < self._required_frames:
                    return  # keep waiting for healthy frames; deadline bounds this
                self._authorize(now)
            return
        if self.phase != "probe":
            return

        self.scheduler.tick(now)
        active = self.scheduler.active
        if self._pulse_was_active and active is None:
            if self._pulse_started_s is not None:
                self._on_time[self._channel] += (
                    self.scheduler.last_stop_s - self._pulse_started_s)
                self._pulse_started_s = None
            if self._on_time[self._channel] > self._max_on_time + 1e-9:
                self._fail(f"on_time_budget_exceeded:channel{self._channel}")
                return
            self._pulses_done += 1
            self._settle_until = self.scheduler.last_stop_s + self._settle_s
            self._next_start_s = self._settle_until
            if self._pulses_done == self._pulse_count:
                self._leg_window_start = self.scheduler.last_stop_s
            self.events.append({"t_s": now, "event": "pulse_expired",
                                "channel": self._channel, "leg": _LEGS[self._leg],
                                "pulses_done": self._pulses_done,
                                "settling_until_s": float(self._settle_until)})
        self._pulse_was_active = active is not None

        if self._pulses_done >= self._pulse_count:
            if self._settle_until is not None and now >= self._settle_until:
                self._finalize_leg(now)
            return
        if active is None and self._next_start_s is not None and now >= self._next_start_s:
            self._issue_pulse(now)

    def abort(self, now_s: float, reason: str = "user_stop") -> None:
        """Cancel the active pulse and latch failed; no implicit resume."""
        if self.done or self.failed_reason:
            return
        now = float(now_s)
        self._abort_active(now)
        self.failed_reason = f"aborted:{reason}"
        self.phase = "failed"
        self.events.append({"t_s": now, "event": "failed", "reason": self.failed_reason})

    # ------------------------------------------------------------------ #
    # phase transitions
    # ------------------------------------------------------------------ #
    def _authorize(self, now: float) -> None:
        assert self._t0 is not None
        i0 = int(np.searchsorted(np.asarray(self._gyro_t), self._t0))
        i1 = int(np.searchsorted(np.asarray(self._gyro_t),
                                 self._t0 + self._stationary_s, side="right"))
        if i1 - i0 < _MIN_BIAS_SAMPLES:
            self._fail("insufficient_bias_samples")
            return
        self._bias = np.mean(np.asarray(self._gyro_w[i0:i1]), axis=0)

        mean = {}
        flat_parts = []
        for mid in self._expected_ids:
            stack = np.asarray([vis[mid] for _, vis in self._baseline_frames])
            mean[mid] = stack.mean(axis=0)
            spread = float(np.max(np.linalg.norm(stack - mean[mid], axis=2)))
            if spread > _BASELINE_SPREAD_PX:
                self._fail(f"baseline_unstable:id{mid}:spread={spread:.3f}px")
                return
            if mid in _MOVING_IDS:
                flat_parts.append(mean[mid].reshape(-1))
        self._baseline_mean = mean
        self._baseline_flat = np.concatenate(flat_parts)

        T_w_m0 = self.kin.body_pose(self.reference_q_rad,
                                    str(self._marker_by_id[0]["body"])) @ self._T_bm[0]
        rvec, tvec, err = self._solve_board_pnp(mean[0], _invert(T_w_m0))
        if rvec is None:
            return  # _solve_board_pnp already failed the session
        self._rvec, self._tvec, self._pnp_rmse_px = rvec, tvec, err
        self._ref_uv = self._project_flat(self.reference_q_rad)

        self.phase = "probe"
        self.events.append({"t_s": now, "event": "motion_authorized",
                            "gyro_bias_rad_s": [float(v) for v in self._bias],
                            "baseline_frames": len(self._baseline_frames),
                            "camera_pnp_rmse_px": float(err)})
        self._begin_channel(now)

    def _begin_channel(self, now: float) -> None:
        if self._on_time[self._channel] + 2 * self._pulse_count * self._pulse_s \
                > self._max_on_time + 1e-9:
            self._fail(f"on_time_budget_exceeded:channel{self._channel}")
            return
        self._leg = 0
        self._pulses_done = 0
        self._pulse_was_active = False
        self._settle_until = None
        self._leg_window_start = None
        self._leg_path = [0.0, 0.0]
        self._disp_plus = None
        self._next_start_s = now

    def _issue_pulse(self, now: float) -> None:
        self._cmd_id += 1
        electrical = 1 if self._leg == 0 else -1  # RAW channel electrical sign
        cmd = PulseCommand(command_id=self._cmd_id, motor=self._channel,
                           direction=electrical, duration_s=self._pulse_s)
        if not self.scheduler.start(cmd, now):
            reasons = "|".join(str(e.get("reason", ""))
                               for e in self.scheduler.events[-1:])
            self._fail(f"pulse_rejected:channel{self._channel}:{reasons}")
            return
        self._pulses_issued += 1
        self._pulse_started_s = now
        self.events.append({"t_s": now, "event": "pulse_start",
                            "channel": self._channel, "leg": _LEGS[self._leg],
                            "electrical_direction": int(electrical),
                            "duration_s": self._pulse_s,
                            "command_id": int(cmd.command_id)})

    def _finalize_leg(self, now: float) -> None:
        c, leg = self._channel, self._leg
        w0, w1 = float(self._leg_window_start), float(self._settle_until)
        frames = [(t, vis) for (t, vis) in self._frames if w0 - 1e-9 <= t <= w1 + 1e-9]
        if len(frames) < _MIN_LEG_FRAMES:
            self._fail(f"insufficient_frames:channel{c}:{_LEGS[leg]}:n={len(frames)}")
            return
        mats = np.asarray([np.concatenate([vis[mid].reshape(-1)
                                           for mid in _MOVING_IDS]) for _, vis in frames])
        disp = mats.mean(axis=0) - self._baseline_flat
        self._probes.append({"t_s": now, "channel": c, "leg": _LEGS[leg],
                             "window_s": [w0, w1], "frames": len(frames),
                             "path_rad": float(self._leg_path[leg]),
                             "on_time_s": float(self._on_time[c])})
        self.events.append({"t_s": now, "event": "leg_measured",
                            "channel": c, "leg": _LEGS[leg], "frames": len(frames)})
        if leg == 0:
            self._disp_plus = disp
            self._leg = 1
            self._pulses_done = 0
            self._pulse_was_active = False
            self._settle_until = None
            self._leg_window_start = None
            self._next_start_s = now
            return
        self._evaluate_channel(now, self._disp_plus, disp)

    def _evaluate_channel(self, now: float, disp_out: np.ndarray,
                          disp_end: np.ndarray) -> None:
        """Gate one finished channel; latches failure or stores evidence."""
        c = self._channel
        # ---- outgoing leg: hypothesis table + strict best ------------------
        cands_out = self._candidate_table(disp_out)
        best, second = cands_out[0], cands_out[1]
        margin = second["rmse_px"] - best["rmse_px"]
        if best["rmse_px"] > self._max_fit_rmse_px:
            self._fail(f"poor_fit:channel{c}:plus:rmse={best['rmse_px']:.4f}px")
            return
        if margin < self._min_margin_px:
            self._fail("ambiguous_hypothesis:channel%d:plus:%s~%s:margin=%.4fpx"
                       % (c, self._joint_names[best["joint"]],
                          self._joint_names[second["joint"]], margin))
            return
        if abs(best["angle_rad"]) < self._min_excitation:
            self._fail("insufficient_excitation:channel%d:plus=%.3fdeg"
                       % (c, abs(np.rad2deg(best["angle_rad"]))))
            return

        # ---- coupled-response cross-check: full 4-joint increment fit ------
        full = self._fit_full(disp_out, best["joint"], best["angle_rad"])
        order = list(np.argsort(-np.abs(np.asarray(full["delta_rad"]))))
        primary, secondary = int(order[0]), int(order[1])
        improvement = best["rmse_px"] - full["rmse_px"]
        if abs(full["delta_rad"][secondary]) >= _COUPLED_SECONDARY_RAD and \
                improvement >= _COUPLED_IMPROVEMENT_PX:
            self._fail("coupled_response:channel%d:secondary%s=%.3fdeg"
                       % (c, self._joint_names[secondary],
                          abs(np.rad2deg(full["delta_rad"][secondary]))))
            return

        # ---- return leg: same joint, opposite sign, adequate excitation ----
        disp_ret = disp_end - disp_out
        cands_ret = self._candidate_table(disp_ret)
        rbest, rsecond = cands_ret[0], cands_ret[1]
        rmargin = rsecond["rmse_px"] - rbest["rmse_px"]
        if rbest["rmse_px"] > self._max_fit_rmse_px:
            self._fail(f"poor_fit:channel{c}:minus:rmse={rbest['rmse_px']:.4f}px")
            return
        if rmargin < self._min_margin_px:
            self._fail("ambiguous_hypothesis:channel%d:minus:%s~%s:margin=%.4fpx"
                       % (c, self._joint_names[rbest["joint"]],
                          self._joint_names[rsecond["joint"]], rmargin))
            return
        if rbest["joint"] != best["joint"]:
            self._fail("return_joint_mismatch:channel%d:%svs%s"
                       % (c, self._joint_names[best["joint"]],
                          self._joint_names[rbest["joint"]]))
            return
        if abs(rbest["angle_rad"]) < self._min_excitation:
            self._fail("insufficient_excitation:channel%d:minus=%.3fdeg"
                       % (c, abs(np.rad2deg(rbest["angle_rad"]))))
            return
        if np.sign(rbest["angle_rad"]) != -np.sign(best["angle_rad"]):
            self._fail(f"return_direction_mismatch:channel{c}")
            return
        ratio = abs(rbest["angle_rad"]) / abs(best["angle_rad"])
        if not (_RETURN_RATIO_RANGE[0] <= ratio <= _RETURN_RATIO_RANGE[1]):
            self._fail("return_gain_mismatch:channel%d:ratio=%.3f" % (c, ratio))
            return

        # ---- near-baseline return ------------------------------------------
        a_end, rmse_end = self._fit_scalar(disp_end, best["joint"])
        if abs(a_end) >= self._min_excitation:
            self._fail("did_not_return:channel%d=%.3fdeg" % (c, abs(np.rad2deg(a_end))))
            return

        evidence = {
            "assigned_joint": int(best["joint"]),
            "joint_name": self._joint_names[int(best["joint"])],
            "outgoing": {**best, "runner_up_joint": int(second["joint"]),
                         "margin_px": float(margin), "candidates": cands_out},
            "return_delta": {**rbest, "runner_up_joint": int(rsecond["joint"]),
                             "margin_px": float(rmargin), "candidates": cands_ret},
            "end_offset": {"angle_rad": float(a_end), "rmse_px": float(rmse_end)},
            "full_fit": {"delta_rad": [float(v) for v in full["delta_rad"]],
                         "rmse_px": float(full["rmse_px"]),
                         "primary_joint": primary,
                         "secondary_joint": secondary,
                         "secondary_max_rad": float(abs(full["delta_rad"][secondary])),
                         "improvement_px": float(improvement)},
            "on_time_s": float(self._on_time[c]),
            "pulses": int(2 * self._pulse_count),
            "path_out_rad": float(self._leg_path[0]),
            "path_return_rad": float(self._leg_path[1]),
        }
        self._channel_evidence[c] = evidence
        self.events.append({"t_s": now, "event": "channel_evaluated", "channel": c,
                            "assigned_joint": evidence["assigned_joint"],
                            "angle_rad": best["angle_rad"],
                            "rmse_px": best["rmse_px"], "margin_px": margin})

        if self._channel + 1 < _N:
            self._channel += 1
            self._begin_channel(now)
            return
        self._finish(now)

    def _finish(self, now: float) -> None:
        assigned = [int(ev["assigned_joint"]) for ev in self._channel_evidence]
        if len(set(assigned)) != _N:
            seen: Dict[int, List[int]] = {}
            for ch, j in enumerate(assigned):
                seen.setdefault(j, []).append(ch)
            j, chans = next(iter(sorted(seen.items(), key=lambda kv: -len(kv[1]))))
            self._fail("duplicate_assignment:joint%s:channels%s"
                       % (self._joint_names[j], "+".join(str(x) for x in chans)))
            return
        j2c = np.zeros(_N, dtype=int)
        signs = np.zeros(_N, dtype=int)
        for ch, j in enumerate(assigned):
            j2c[j] = ch
            signs[j] = 1 if self._channel_evidence[ch]["outgoing"]["angle_rad"] > 0 else -1
        self._joint_to_channel = j2c
        self._learned_signs = signs
        self.phase = "ready"
        self.done = True
        self.events.append({"t_s": now, "event": "identification_complete",
                            "joint_to_channel": j2c.tolist(),
                            "direction_signs": signs.tolist()})

    # ------------------------------------------------------------------ #
    # pixel-displacement model selection (Pinocchio projections only)
    # ------------------------------------------------------------------ #
    def _corners_world(self, q: np.ndarray) -> np.ndarray:
        key = tuple(np.round(np.asarray(q, dtype=float), 12).tolist())
        hit = self._world_cache.get(key)
        if hit is not None:
            return hit
        qq = np.asarray(q, dtype=float).reshape(-1)
        X = np.empty((len(_MOVING_IDS), 4, 3))
        for k, mid in enumerate(_MOVING_IDS):
            m = self._marker_by_id[mid]
            T_wm = self.kin.body_pose(qq, str(m["body"])) @ self._T_bm[mid]
            X[k] = (T_wm[:3, :3] @ self._corners_m[mid].T + T_wm[:3, 3:4]).T
        self._world_cache[key] = X
        return X

    def _project_flat(self, q: np.ndarray) -> np.ndarray:
        uv, _ = cv2.projectPoints(self._corners_world(q).reshape(-1, 3),
                                  self._rvec, self._tvec, self._K, self._dist)
        return uv.reshape(-1)

    def _pred_disp(self, q: np.ndarray) -> np.ndarray:
        return self._project_flat(q) - self._ref_uv

    def _scalar_q(self, joint: int, angle: float) -> np.ndarray:
        q = self.reference_q_rad.copy()
        q[joint] += angle
        return q

    def _fit_scalar(self, disp: np.ndarray, joint: int) -> Tuple[float, float]:
        """Signed scalar angle of one logical-joint hypothesis, px residuals."""
        bound = self._max_excursion
        d0 = self._pred_disp(self._scalar_q(joint, _FIT_NOM_RAD))
        dd = float(d0 @ d0)
        a0 = 0.0 if dd < 1e-15 else float(np.clip((disp @ d0) / dd, -bound, bound))
        sol = least_squares(
            lambda p: disp - self._pred_disp(self._scalar_q(joint, float(p[0]))),
            np.array([a0]), bounds=(-bound, bound), method="trf",
            x_scale="jac", max_nfev=80)
        a = float(sol.x[0])
        resid = disp - self._pred_disp(self._scalar_q(joint, a))
        return a, float(np.sqrt(np.mean(resid * resid)))

    def _candidate_table(self, disp: np.ndarray) -> List[Dict[str, Any]]:
        cands = []
        for j in range(_N):
            a, rmse = self._fit_scalar(disp, j)
            cands.append({"joint": j, "angle_rad": float(a), "rmse_px": float(rmse)})
        cands.sort(key=lambda e: e["rmse_px"])
        return cands

    def _fit_full(self, disp: np.ndarray, seed_joint: int, seed_angle: float) -> Dict[str, Any]:
        """Diagnostic full four-joint increment fit (same projection model)."""
        bound = self._max_excursion
        x0 = np.zeros(_N)
        x0[seed_joint] = float(np.clip(seed_angle, -bound, bound))
        sol = least_squares(
            lambda x: disp - self._pred_disp(self.reference_q_rad + x),
            x0, bounds=(-bound * np.ones(_N), bound * np.ones(_N)),
            method="trf", x_scale="jac", max_nfev=300)
        resid = disp - self._pred_disp(self.reference_q_rad + sol.x)
        return {"delta_rad": sol.x.tolist(),
                "rmse_px": float(np.sqrt(np.mean(resid * resid)))}

    def _solve_board_pnp(self, corners_img: np.ndarray, T_m0_w: np.ndarray
                         ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
        """ID0 PnP on pixels (estimator pattern); sets failure on rejection."""
        obj0 = self._corners_m[0].reshape(4, 1, 3)
        img = np.asarray(corners_img, dtype=np.float64).reshape(4, 1, 2)
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            obj0, img, self._K, self._dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            self._fail("pnp_failed:no_solution")
            return None, None, None
        valid = []
        for r, t, e in zip(rvecs, tvecs, np.asarray(errs, dtype=float).reshape(-1)):
            R, _ = cv2.Rodrigues(np.asarray(r, dtype=float).reshape(3))
            X_c = R @ obj0.reshape(4, 3).T + np.asarray(t, dtype=float).reshape(3, 1)
            if np.all(X_c[2, :] > 1e-6):
                valid.append((np.asarray(r, dtype=float).reshape(3),
                              np.asarray(t, dtype=float).reshape(3), float(e)))
        if not valid:
            self._fail("pnp_failed:no_positive_depth_solution")
            return None, None, None
        valid.sort(key=lambda v: v[2])
        if len(valid) > 1 and (valid[1][2] - valid[0][2]) <= _PNP_AMBIGUITY_TOL_PX:
            self._fail("pnp_ambiguous:planar_tie_rmse=%.4fpx" % valid[0][2])
            return None, None, None
        rvec_m, tvec_m, err = valid[0]
        if not np.isfinite(err) or err > _PNP_RMSE_THRESH_PX:
            self._fail(f"pnp_failed:rmse={err:.4f}px")
            return None, None, None
        R_cm, _ = cv2.Rodrigues(rvec_m)
        T_c_m = np.eye(4)
        T_c_m[:3, :3] = R_cm
        T_c_m[:3, 3] = tvec_m
        T_c_w = T_c_m @ T_m0_w
        rvec_w, _ = cv2.Rodrigues(T_c_w[:3, :3])
        return rvec_w.reshape(3), T_c_w[:3, 3].copy(), float(err)

    # ------------------------------------------------------------------ #
    # failure bookkeeping
    # ------------------------------------------------------------------ #
    def _anchor(self, t: float) -> None:
        self._latest_s = max(self._latest_s, t)
        if self._t0 is None:
            self._t0 = t
            self.events.append({"t_s": t, "event": "session_start",
                                "expected_duration_s": self.expected_duration_s})

    def _abort_active(self, now: float) -> None:
        if self.scheduler.active is not None:
            if self._pulse_started_s is not None:
                self._on_time[self._channel] += max(0.0, now - self._pulse_started_s)
                self._pulse_started_s = None
            self.scheduler.stop(now, "identification_abort")

    def _fail(self, reason: str) -> None:
        if self.failed_reason:
            return
        self._abort_active(self._latest_s)
        self.failed_reason = str(reason)
        self.phase = "failed"
        self.events.append({"t_s": self._gyro_t[-1] if self._gyro_t else
                            (self._frames[-1][0] if self._frames else None),
                            "event": "failed", "reason": self.failed_reason})

    # ------------------------------------------------------------------ #
    # results
    # ------------------------------------------------------------------ #
    def result(self) -> Dict[str, Any]:
        """Verified ``finger-motor-mapping-1`` profile; raises otherwise."""
        if self.failed_reason:
            raise RuntimeError(f"motor identification failed: {self.failed_reason}")
        if not self.done:
            raise RuntimeError("motor identification session not done; "
                               "cannot produce a profile")
        if self._result is None:
            per_channel = {}
            for ch, ev in enumerate(self._channel_evidence):
                entry = {k: copy.deepcopy(v) for k, v in ev.items()
                         if k not in ("outgoing", "return_delta")}
                for key in ("outgoing", "return_delta"):
                    e = dict(ev[key])
                    e["angle_rad"] = float(e["angle_rad"])
                    e["rmse_px"] = float(e["rmse_px"])
                    entry[key] = e
                per_channel[str(ch)] = entry
            on_time = {str(i): float(t) for i, t in enumerate(self._on_time)}
            self._result = {
                "schema": PROFILE_SCHEMA,
                "joint_names": list(self._joint_names),
                "joint_to_channel": self._joint_to_channel.tolist(),
                "direction_signs": self._learned_signs.tolist(),
                "reference_q_rad": [float(v) for v in self.reference_q_rad],
                "reference_source": "user_declared",
                "reference_verified": False,
                "quality": {
                    "verified": True,
                    "per_channel": per_channel,
                    "assignment": {
                        "joint_to_channel": self._joint_to_channel.tolist(),
                        "unique": True,
                    },
                    "gyro_bias_rad_s": [float(v) for v in self._bias],
                    "camera_pnp_rmse_px": float(self._pnp_rmse_px),
                    "baseline_frames": len(self._baseline_frames),
                    "n_imu_samples": self._n_imu,
                    "n_images": self._n_images,
                    "max_fit_rmse_px": self._max_fit_rmse_px,
                    "min_candidate_margin_px": self._min_margin_px,
                },
                "budget": {
                    "max_on_time_per_channel_s": self._max_on_time,
                    "per_channel_on_time_s": on_time,
                    "max_excursion_deg": float(np.rad2deg(self._max_excursion)),
                    "min_excitation_deg": float(np.rad2deg(self._min_excitation)),
                    "expected_duration_s": self.expected_duration_s,
                },
                "probes": copy.deepcopy(self._probes),
                "assumptions": [
                    "start pose is the explicitly declared repeatable reference; no "
                    "automatic zero finding",
                    "mapping is learned from settled marker-corner pixel displacements "
                    "matched against Pinocchio-projected candidate displacement fields "
                    "(nominal mounts; constant mounting errors cancel in displacement)",
                    "camera pose is a pixel-derived ID0 PnP solution from this session's "
                    "baseline; manifest camera truth is never read",
                    "gyro provides bias, excursion and return-motion guards by vector "
                    "norm only; it never classifies the joint (J1/J3/J4 axes parallel)",
                    "channel probes are +pulse_count then -pulse_count electrical pulses "
                    "on RAW channels; no retries or longer pulses on weak response",
                    "ambiguous, coupled, duplicate or unobservable responses abort the "
                    "session instead of forcing a bijection",
                    "identified mapping describes the CURRENT wiring only; profiles saved "
                    "from simulation are not real wiring measurements",
                ],
            }
        return copy.deepcopy(self._result)

    def snapshot(self) -> Dict[str, Any]:
        """JSON progress/failure/quality view (safe before and after failure)."""
        return {
            "schema": _SESSION_SCHEMA,
            "phase": self.phase,
            "done": self.done,
            "failed_reason": self.failed_reason,
            "expected_duration_s": self.expected_duration_s,
            "reference_q_rad": [float(v) for v in self.reference_q_rad],
            "config": copy.deepcopy(self.config),
            "gyro_bias_rad_s": None if self._bias is None else
            [float(v) for v in self._bias],
            "n_imu_samples": self._n_imu,
            "n_images": self._n_images,
            "baseline_frames": len(self._baseline_frames),
            "camera_pnp_rmse_px": self._pnp_rmse_px,
            "per_channel_on_time_s": {str(i): float(t)
                                      for i, t in enumerate(self._on_time)},
            "pulses_issued": self._pulses_issued,
            "channel": self._channel,
            "leg": _LEGS[self._leg] if self.phase == "probe" else None,
            "channel_evidence": copy.deepcopy(self._channel_evidence),
            "joint_to_channel": None if self._joint_to_channel is None
            else self._joint_to_channel.tolist(),
            "direction_signs": None if self._learned_signs is None
            else self._learned_signs.tolist(),
            "probes": copy.deepcopy(self._probes),
            "events": copy.deepcopy(self.events),
        }
