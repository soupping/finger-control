"""Vision (+ optional multi-IMU) pose estimation for the CAD single-finger rig.

``PoseEstimator`` relocalizes the camera from ID0 board corners (``SOLVEPNP_IPPE_SQUARE``),
fits active marker corners through Pinocchio FK (``finger_sim.kinematics.Kinematics``),
and optionally fuses multi-IMU gyro/accelerometer measurements.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError as _exc:  # pragma: no cover
    raise ImportError(
        "finger_sim.estimation requires opencv-contrib-python-headless (cv2.aruco)"
    ) from _exc

try:
    from scipy.optimize import least_squares
except ImportError as _exc:  # pragma: no cover
    raise ImportError("finger_sim.estimation requires scipy") from _exc

from .kinematics import Kinematics
from .marker_detection import ArucoDetector

__all__ = ["PoseEstimator", "detect_markers", "truth_world_from_camera"]

DEFAULT_DICTIONARY = "DICT_4X4_50"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _invert(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def _vec3(value: Any, name: str) -> np.ndarray:
    a = np.asarray(value, dtype=float).reshape(-1)
    if a.size != 3 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite length-3 vector, got {value!r}")
    return a


# ---------------------------------------------------------------------------
# aruco detection (OpenCV >= 4.7 / locked 4.14 API)
# ---------------------------------------------------------------------------


def detect_markers(
    image_bgr: np.ndarray, dictionary_name: str = DEFAULT_DICTIONARY
) -> Dict[int, np.ndarray]:
    """Module-level ArUco detection: id -> (4,2) pixel corners (ArUco order).

    Prefer ``PoseEstimator.detect_markers`` in loops so the detector is reused.
    """
    if image_bgr is None:
        return {}
    return ArucoDetector(dictionary_name).detect(image_bgr)


def truth_world_from_camera(manifest: Dict[str, Any]) -> np.ndarray:
    """Manifest camera pose, for EVALUATION ONLY (never used by the estimator)."""
    return np.asarray(manifest["camera"]["world_from_camera_cv"], dtype=float).reshape(4, 4)


# ---------------------------------------------------------------------------
# estimator
# ---------------------------------------------------------------------------
class PoseEstimator:
    """Marker-based 4-DOF finger pose estimator with optional 4x6-axis IMU
    fusion (one IMU per joint link, stacked sensor-frame gyro equations).

    Statuses: ``"tracked"`` (vision update accepted AND the converged
    Jacobian has full rank over all 4 joints), ``"predicted"`` (propagated /
    weakly / partially observed state; drift is expected and reported),
    ``"uninitialized"`` (no camera calibration or no lock yet; output stays
    at the rest configuration).
    """

    def __init__(self, manifest: Dict[str, Any], use_imu: bool = True,
                 calibration: Optional[Dict[str, Any]] = None, **cfg: Any):
        if calibration is not None:
            # validated deep copy with fitted marker1..4 mounts (REPLACE
            # semantics, idempotent); pass the NOMINAL manifest here --
            # pre-applying apply_marker_calibration is redundant.  The camera
            # stays nominal and MUST be relocalized from fresh pixels (the
            # profile's session_camera_from_world is intentionally ignored)
            from .calibration import calibrated_manifest
            manifest = calibrated_manifest(manifest, calibration)
        self.manifest = manifest

        # Shared Pinocchio kinematics (URDF-loaded), one instance per estimator.
        self.kin = Kinematics(manifest)

        # --- camera intrinsics: calibrated input, trusted as given -------
        cam = manifest["camera"]
        self._K = np.asarray(cam["K"], dtype=float).reshape(3, 3)
        self._dist = np.asarray(cam.get("distortion", np.zeros(5)), dtype=float).reshape(-1)

        # --- markers (manifest is authoritative; no shape guessing) ------
        self._markers = list(manifest["markers"])
        self._marker_by_id = {int(m["id"]): m for m in self._markers}

        # --- joints / exploration bounds ---------------------------------
        self._joints = list(manifest["joints"])
        self._n = len(self._joints)
        rng = np.array(
            [np.asarray(j["range_rad"], dtype=float).reshape(-1)[:2] for j in self._joints]
        )
        self._q_lo = rng[:, 0]
        self._q_hi = rng[:, 1]

        # --- IMU mounting (packets themselves come from the runner) ------
        # manifest["imus"]: one 6-axis unit per joint link, imu_j1..imu_j4.
        # Only the mounting transform is used here; noise is the runner's job.
        imus = manifest.get("imus")
        if not isinstance(imus, list) or not imus:
            raise KeyError("manifest is missing 'imus' (one 6-axis IMU per "
                           "joint link); model/manifest contract violated")
        self._imus: List[Dict[str, Any]] = []
        seen_imu_names = set()
        for k, entry in enumerate(imus):
            name = str(entry["name"])
            if name in seen_imu_names:
                raise ValueError(f"duplicate manifest imu name {name!r}")
            seen_imu_names.add(name)
            T_bs = np.asarray(entry["T_body_sensor"], dtype=float).reshape(4, 4)
            if not np.all(np.isfinite(T_bs)):
                raise ValueError(f"manifest imus[{k}] ({name}) T_body_sensor "
                                 "must be finite")
            self._imus.append({
                "name": name,
                "body": str(entry["body"]),
                "R_sb": np.ascontiguousarray(T_bs[:3, :3]),  # sensor <- body
            })
        self._imu_by_name = {e["name"]: e for e in self._imus}
        self.use_imu = bool(use_imu)
        self._g = np.asarray(
            manifest["reference_dynamics"]["gravity_m_s2"], dtype=float
        ).reshape(3)

        # --- fixed ID0 board geometry (q-independent) --------------------
        m0 = self._marker_by_id[0]
        T_w_m0 = self.kin.body_pose(np.zeros(self._n), str(m0["body"])) @ np.asarray(
            m0["T_body_marker"], dtype=float
        ).reshape(4, 4)
        self._T_m0_w = _invert(T_w_m0)  # marker0-frame <- world
        self._obj0 = np.asarray(m0["corners_marker_m"], dtype=float).reshape(4, 1, 3)

        # --- aruco ---------------------------------------------------------
        self._aruco = ArucoDetector(str(manifest["marker_dictionary"]))

        # --- state ---------------------------------------------------------
        self._q = np.zeros(self._n)
        self._qdot = np.zeros(self._n)
        self._t_prev: Optional[float] = None
        self._imu_last_t: Dict[str, float] = {}  # per sensor: last accepted stamp
        self._ever_tracked = False
        self._rvec: Optional[np.ndarray] = None  # world -> camera (from pixels)
        self._tvec: Optional[np.ndarray] = None
        self._extr_source: Optional[str] = None
        self._pnp_rmse: Optional[float] = None
        self._vision_covariance: Optional[np.ndarray] = None

        # --- tunables --------------------------------------------------------
        self.pixel_sigma = float(cfg.get("pixel_sigma", 1.0))
        self.accel_dir_sigma = float(cfg.get("accel_dir_sigma", 0.03))
        self.gyro_gate_rad_s = float(cfg.get("gyro_gate_rad_s", 0.35))
        self.accel_gate_frac = float(cfg.get("accel_gate_frac", 0.12))
        self.pnp_rmse_thresh_px = float(cfg.get("pnp_rmse_thresh_px", 2.0))
        self.pnp_ambiguity_tol_px = float(cfg.get("pnp_ambiguity_tol_px", 0.75))
        self.max_pixel_rmse_px = float(cfg.get("max_pixel_rmse_px", 10.0))
        self.max_nfev = int(cfg.get("max_nfev", 80))
        # singular-value floor (px per rad, residuals are scaled by pixel_sigma)
        self.obs_sv_min_px_per_rad = float(cfg.get("obs_sv_min_px_per_rad", 1.0))
        self.qdot_limit_rad_s = float(cfg.get("qdot_limit_rad_s", 8.0))
        self.qdot_lowpass_alpha = float(cfg.get("qdot_lowpass_alpha", 0.5))
        self.cache_extrinsics = bool(cfg.get("cache_extrinsics", True))
        # per-sensor packet admission; stamps are simulation sample times
        self.imu_max_age_s = float(cfg.get("imu_max_age_s", 0.050))
        self.imu_future_tol_s = float(cfg.get("imu_future_tol_s", 1e-6))

    # ------------------------------------------------------------------ #
    # kinematics forwarders (shared Pinocchio instance; no local FK)
    # ------------------------------------------------------------------ #
    def set_camera_calibration(
        self, camera_from_world: Sequence[float], source: str = "micro_calibration"
    ) -> None:
        """Install pixel-derived world->camera extrinsics explicitly.

        ``camera_from_world`` is a 4x4 pose (e.g. a calibration session's
        fitted ``session_camera_from_world``) -- NEVER the manifest ground
        truth.  The solution is kept cached like a PnP result; a later call
        re-localizes.  A persisted profile loaded WITHOUT this setter simply
        obtains a fresh ID0 PnP from the first pixels.
        """
        T = np.asarray(camera_from_world, dtype=float).reshape(4, 4)
        if not np.all(np.isfinite(T)):
            raise ValueError("camera_from_world must be a finite 4x4 matrix")
        if np.linalg.norm(T[:3, :3].T @ T[:3, :3] - np.eye(3)) > 1e-6:
            raise ValueError("camera_from_world rotation is not orthonormal")
        rvec, _ = cv2.Rodrigues(T[:3, :3])
        self._rvec = rvec.reshape(3)
        self._tvec = T[:3, 3].copy()
        self._extr_source = str(source)
        self._pnp_rmse = None

    def body_pose(self, q_rad: Sequence[float], body: str) -> np.ndarray:
        """World-from-body 4x4 via the shared ``Kinematics`` (Pinocchio URDF)."""
        return self.kin.body_pose(q_rad, body)

    def marker_corners_world(
        self, q_rad: Sequence[float], marker: Any
    ) -> np.ndarray:
        """4x3 world coordinates of a marker's corners (ArUco order) at ``q_rad``.

        ``marker`` may be the manifest marker dict or a marker id.
        """
        if isinstance(marker, (int, np.integer)):
            marker = self._marker_by_id[int(marker)]
        T_wb = self.kin.body_pose(q_rad, str(marker["body"]))
        T_wm = T_wb @ np.asarray(marker["T_body_marker"], dtype=float).reshape(4, 4)
        pts = np.asarray(marker["corners_marker_m"], dtype=float).reshape(4, 3)
        return (T_wm[:3, :3] @ pts.T + T_wm[:3, 3:4]).T

    # ------------------------------------------------------------------ #
    # detection
    # ------------------------------------------------------------------ #
    def detect_markers(self, image_bgr: np.ndarray) -> Dict[int, np.ndarray]:
        """Real ArUco detection on rendered pixels: id -> (4,2) corners."""
        if image_bgr is None:
            return {}
        return self._aruco.detect(image_bgr)

    # ------------------------------------------------------------------ #
    # per-frame update
    # ------------------------------------------------------------------ #
    def update(
        self,
        image_bgr: Optional[np.ndarray],
        imu_measurements: Optional[Dict[str, Dict[str, Any]]] = None,
        timestamp_s: Optional[float] = None,
        *,
        detections: Optional[Dict[int, np.ndarray]] = None,
        joint_prior: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """One estimator step.  Returns q/qdot/status + observation quality.

        ``imu_measurements`` maps manifest IMU names (``imu_j1``..``imu_j4``)
        to raw sensor-frame packets ``{"gyro_sensor_rad_s": (3,),
        "accel_sensor_m_s2": (3,), "timestamp_s": float}`` (the runner adds
        noise; timestamps are simulation sample times).  Ground-truth
        simulator state is never consumed.  An absent dict, a missing name,
        a malformed packet or a stale / future / out-of-order stamp excludes
        that sensor for this step and is reported in ``notes`` and
        ``imu_sensors`` -- never silently filled in.
        """
        notes: List[str] = []
        self._vision_covariance = None
        if detections is not None and image_bgr is not None:
            raise ValueError("supply image_bgr or precomputed detections, not both")
        if detections is None:
            vis = self.detect_markers(image_bgr) if image_bgr is not None else {}
        else:
            vis = {int(i): np.asarray(c, dtype=float).reshape(4, 2)
                   for i, c in detections.items()}
            if any(not np.isfinite(c).all() for c in vis.values()):
                raise ValueError("marker corners must be finite")
        if joint_prior is not None:
            prior = np.asarray(joint_prior, dtype=float)
            if (prior.shape != (self._n,) or not np.isfinite(prior).all()
                    or np.any(prior < self._q_lo) or np.any(prior > self._q_hi)):
                raise ValueError("joint_prior must be finite and inside model bounds")
            self._q = prior.copy()
        known_vis = sorted(i for i in vis if i in self._marker_by_id)
        imu_packets = self._collect_imu(imu_measurements, timestamp_s, notes)
        gyro_packets = [p for p in imu_packets if p["gyro"] is not None]
        dt = self._step_dt(timestamp_s, notes)
        q_prev = self._q.copy()
        if self._ever_tracked:
            self._propagate(dt, gyro_packets, notes)

        calibrated = self._ensure_extrinsic(vis, notes)
        active = [(self._marker_by_id[i], vis[i]) for i in known_vis if i != 0]
        gates = [(p["name"], p["gate"]) for p in imu_packets
                 if p["gate"] is not None]

        if not calibrated:
            if self._ever_tracked:
                status = "predicted"
                notes.append("extrinsic_lost")
            else:
                self._q[:] = 0.0
                self._qdot[:] = 0.0
                status = "uninitialized"
            return self._pack(status, known_vis, None, notes, 0, dt, imu_packets, None, None)

        obs_rank: Optional[int] = None
        obs_sv_min: Optional[float] = None

        if active:
            x0 = np.clip(self._q, self._q_lo, self._q_hi)
            sol = least_squares(
                self._residual,
                x0,
                args=(active, gates),
                bounds=(self._q_lo, self._q_hi),
                method="trf",
                x_scale="jac",
                max_nfev=self.max_nfev,
            )
            rmse = float(self._pixel_rmse_px(sol.x, active))
            if sol.success and np.isfinite(rmse) and rmse <= self.max_pixel_rmse_px:
                # Observability of all 4 DOF from the converged Jacobian
                # (rows: pixel residuals px/sigma + gated accel direction).
                _, sv, Vt = np.linalg.svd(np.asarray(sol.jac, dtype=float), full_matrices=False)
                if sv.size:
                    sv_min = float(sv[-1])
                    sv_floor = max(float(sv[0]) * 1e-6, self.obs_sv_min_px_per_rad)
                    obs_rank = int(np.sum(sv > sv_floor))
                    obs_sv_min = sv_min
                else:  # pragma: no cover - jac always has 4 columns here
                    obs_rank = 0
                    obs_sv_min = 0.0
                if sv.size:
                    scale = max(1., float(sol.fun @ sol.fun) / max(1, len(sol.fun)-obs_rank))
                    variances = np.full(self._n, 1.)
                    observed = sv > sv_floor
                    variances[observed] = scale / np.square(sv[observed])
                    self._vision_covariance = (Vt.T * variances) @ Vt
                    self._vision_covariance += self._pnp_joint_covariance(sol, active)

                self._q = np.clip(sol.x, self._q_lo, self._q_hi)
                fd = (self._q - q_prev) / dt if (dt is not None and self._ever_tracked) else None
                first_lock = not self._ever_tracked
                self._ever_tracked = True
                self._update_qdot(self._q, fd, gyro_packets)
                if obs_rank == self._n:
                    status = "tracked"
                else:
                    status = "predicted"
                    notes.append(f"partial_observable:rank={obs_rank}/{self._n}")
                    if first_lock:
                        notes.append("initial_lock_from_partial_observation")
                return self._pack(
                    status, known_vis, rmse, notes, len(active), dt, imu_packets,
                    obs_rank, obs_sv_min,
                )
            if not sol.success:
                notes.append("lsq_not_converged")
            if not np.isfinite(rmse):
                notes.append("lsq_invalid_residual")
            else:
                notes.append(f"vision_rejected:pixel_rmse={rmse:.2f}px")

        if self._ever_tracked:
            status = "predicted"
            if active:
                notes.append("degenerate_observation")
        else:
            status = "uninitialized"
        return self._pack(status, known_vis, None, notes, 0, dt, imu_packets,
                          obs_rank, obs_sv_min)

    # ------------------------------------------------------------------ #
    # camera extrinsics from pixels only (PnP on fixed ID0 board)
    # ------------------------------------------------------------------ #
    def _ensure_extrinsic(self, vis: Dict[int, np.ndarray], notes: List[str]) -> bool:
        # fixed camera: once a valid pixel-derived solution exists (PnP or an
        # explicit ``set_camera_calibration``), keep it cached; the explicit
        # setter is the re-localization path
        if self._rvec is not None and self.cache_extrinsics:
            if self._extr_source == "pnp":
                self._extr_source = "cache"
            return True
        if 0 in vis:
            sol = self._solve_board_pnp(vis[0])
            if sol is not None:
                self._rvec, self._tvec = sol
                self._extr_source = "pnp"
                return True
            notes.append(f"pnp_rejected:rmse={self._pnp_rmse}")
        if self._rvec is not None and self.cache_extrinsics:
            self._extr_source = "cache"
            return True
        self._rvec = None
        self._extr_source = None
        return False

    def _solve_board_pnp(
        self, corners_img: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """PnP on the planar ID0 square; returns world->camera (rvec, tvec)."""
        img = np.asarray(corners_img, dtype=np.float64).reshape(4, 1, 2)
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            self._obj0, img, self._K, self._dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok:
            self._pnp_rmse = None
            return None
        cands = [
            (
                np.asarray(r, dtype=float).reshape(3),
                np.asarray(t, dtype=float).reshape(3),
                float(e),
            )
            for r, t, e in zip(rvecs, tvecs, np.asarray(errs, dtype=float).reshape(-1))
        ]
        # planar two-fold ambiguity: keep only positive-depth branches
        valid = [c for c in cands if self._marker_depth_ok(c[0], c[1])]
        if not valid:
            self._pnp_rmse = None
            return None
        valid.sort(key=lambda c: c[2])

        if len(valid) > 1 and self._tvec is not None:
            lo, hi = valid[0], valid[1]
            if (hi[2] - lo[2]) <= self.pnp_ambiguity_tol_px:
                # both branches reproject equally well: keep temporal continuity
                _, t_lo = self._to_world_frame(lo[0], lo[1])
                _, t_hi = self._to_world_frame(hi[0], hi[1])
                if np.linalg.norm(t_hi - self._tvec) < np.linalg.norm(t_lo - self._tvec):
                    valid = [hi]

        rvec_m, tvec_m, err = valid[0]
        self._pnp_rmse = float(err)
        if not np.isfinite(err) or err > self.pnp_rmse_thresh_px:
            return None
        return self._to_world_frame(rvec_m, tvec_m)

    def _marker_depth_ok(self, rvec: np.ndarray, tvec: np.ndarray) -> bool:
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3))
        X_c = R @ self._obj0.reshape(4, 3).T + np.asarray(tvec, dtype=float).reshape(3, 1)
        return bool(np.all(X_c[2, :] > 1e-6))

    def _to_world_frame(
        self, rvec_m: np.ndarray, tvec_m: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compose marker0->camera with known marker0<-world to get world->camera."""
        R_cm, _ = cv2.Rodrigues(np.asarray(rvec_m, dtype=float).reshape(3))
        T_c_m = np.eye(4)
        T_c_m[:3, :3] = R_cm
        T_c_m[:3, 3] = np.asarray(tvec_m, dtype=float).reshape(3)
        T_c_w = T_c_m @ self._T_m0_w
        rvec_w, _ = cv2.Rodrigues(T_c_w[:3, :3])
        return rvec_w.reshape(3), T_c_w[:3, 3].copy()

    # ------------------------------------------------------------------ #
    # residuals / projection
    # ------------------------------------------------------------------ #
    def _project(self, X_w: np.ndarray) -> np.ndarray:
        uv, _ = cv2.projectPoints(
            np.asarray(X_w, dtype=float).reshape(-1, 1, 3),
            self._rvec,
            self._tvec,
            self._K,
            self._dist,
        )
        return uv.reshape(-1, 2)

    def _pixel_rmse_px(
        self, q: np.ndarray, active: Sequence[Tuple[Dict[str, Any], np.ndarray]]
    ) -> float:
        sq = []
        for m, obs in active:
            uv = self._project(self.marker_corners_world(q, m))
            d = obs - uv
            sq.append(np.sum(d * d, axis=1))
        return float(np.sqrt(np.mean(np.concatenate(sq))))

    def _residual(
        self,
        q: np.ndarray,
        active: Sequence[Tuple[Dict[str, Any], np.ndarray]],
        gates: Sequence[Tuple[str, np.ndarray]],
    ) -> np.ndarray:
        parts: List[np.ndarray] = []
        for m, obs in active:
            uv = self._project(self.marker_corners_world(q, m))
            parts.append(((obs - uv) / self.pixel_sigma).ravel())
        for name, gate_hat in gates:
            parts.append(
                (gate_hat - self._specific_force_dir(q, name)) / self.accel_dir_sigma
            )
        return np.concatenate(parts)

    # ------------------------------------------------------------------ #
    # IMU helpers (multi-sensor sensor-frame packets; no simulator state)
    # ------------------------------------------------------------------ #
    def _collect_imu(
        self,
        imu_measurements: Optional[Dict[str, Dict[str, Any]]],
        timestamp_s: Optional[float],
        notes: List[str],
    ) -> List[Dict[str, Any]]:
        """Validate one packet per manifest IMU; returns per-sensor diagnostics.

        Each returned dict carries ``name``, ``gyro`` ((3,) or None),
        ``gate`` (unit gravity direction or None), ``gyro_used`` /
        ``accel_used`` flags, ``age_s`` and an ``excluded`` reason.
        Admission is per sensor and independent:
          * name absent from the dict            -> ``imu_missing:<name>``
          * malformed vector or missing stamp    -> ``imu_invalid:<name>``
          * stamp older than ``imu_max_age_s``   -> ``imu_stale:<name>``
          * stamp in the future, or not strictly newer than this sensor's
            previous accepted stamp              -> ``imu_out_of_order:<name>``
        A replayed or misplaced sample therefore never pollutes the fused
        state; it only shrinks the stacked system (degradation, not
        fabrication).
        """
        if not self.use_imu:
            return []
        now = None if timestamp_s is None else float(timestamp_s)
        if imu_measurements is None:
            notes.append("imu_packets_absent")
            return [{"name": e["name"], "gyro": None, "gate": None,
                     "gyro_used": False, "accel_used": False, "age_s": None,
                     "excluded": "no_packet"} for e in self._imus]
        for key in sorted(set(imu_measurements) - set(self._imu_by_name)):
            notes.append(f"imu_unknown_packet:{key}")
        out: List[Dict[str, Any]] = []
        for entry in self._imus:
            name = entry["name"]
            diag: Dict[str, Any] = {"name": name, "gyro": None, "gate": None,
                                    "gyro_used": False, "accel_used": False,
                                    "age_s": None, "excluded": None}
            item = imu_measurements.get(name)
            if not isinstance(item, dict):
                diag["excluded"] = "missing"
                notes.append(f"imu_missing:{name}")
                out.append(diag)
                continue
            try:
                gyro = _vec3(item.get("gyro_sensor_rad_s"), f"{name}.gyro")
                accel = _vec3(item.get("accel_sensor_m_s2"), f"{name}.accel")
            except ValueError:
                diag["excluded"] = "invalid"
                notes.append(f"imu_invalid:{name}")
                out.append(diag)
                continue
            ts = item.get("timestamp_s")
            try:
                ts = float(ts)
            except (TypeError, ValueError):
                ts = None
            if ts is None or not np.isfinite(ts):
                diag["excluded"] = "invalid"
                notes.append(f"imu_invalid:{name}")
                out.append(diag)
                continue
            if now is not None:
                age = now - ts
                diag["age_s"] = float(age)
                if age < -self.imu_future_tol_s:
                    diag["excluded"] = "future_stamp"
                    notes.append(f"imu_out_of_order:{name}:future_stamp")
                    out.append(diag)
                    continue
                if age > self.imu_max_age_s:
                    diag["excluded"] = "stale"
                    notes.append(f"imu_stale:{name}:age={age:.3f}s")
                    out.append(diag)
                    continue
            last = self._imu_last_t.get(name)
            if last is not None and ts <= last:
                diag["excluded"] = "out_of_order"
                notes.append(f"imu_out_of_order:{name}:ts={ts:.6f}")
                out.append(diag)
                continue
            self._imu_last_t[name] = ts
            diag["gyro"] = gyro
            diag["gyro_used"] = True
            diag["gate"] = self._quasi_static_gate(accel, gyro)
            diag["accel_used"] = diag["gate"] is not None
            out.append(diag)
        return out

    def _gyro_jacobian(self, q: np.ndarray, name: str) -> np.ndarray:
        """3xN map qdot -> angular velocity of IMU ``name``'s body, in ITS
        sensor frame (mounting rotation x shared Pinocchio body Jacobian)."""
        entry = self._imu_by_name[name]
        J_world = np.asarray(
            self.kin.angular_jacobian(q, entry["body"]), dtype=float
        ).reshape(3, self._n)
        R_wb = self.kin.body_pose(q, entry["body"])[:3, :3]
        return entry["R_sb"].T @ R_wb.T @ J_world

    def _qdot_from_gyro(
        self,
        q: np.ndarray,
        gyro_packets: Sequence[Dict[str, Any]],
        prior: np.ndarray,
    ) -> np.ndarray:
        """Rank-split least squares over ALL admitted gyro equations.

        Row block i is ``R_sb_i^T R_wb_i^T J_omega_i(q) qdot = omega_i`` in
        sensor frame i.  SVD ``A = U S Vt`` splits the joint-velocity space:
        directions with singular value above the rank floor are solved from
        the measurement ALONE (no ridge, no prior pull -- the stacked 4-sensor
        system is full rank, so the true rates come back in one step), and
        only the unobservable nullspace falls back to ``prior``.  A single
        tip IMU has a rank-deficient stack (its rows cannot contrast the
        parallel J1/J3/J4 axes); there the prior fills exactly the
        unobservable contrasts and nothing else.
        """
        blocks = [self._gyro_jacobian(q, p["name"]) for p in gyro_packets]
        omega = np.concatenate([p["gyro"] for p in gyro_packets])
        A = blocks[0] if len(blocks) == 1 else np.vstack(blocks)
        U, S, Vt = np.linalg.svd(A, full_matrices=True)
        k = S.size
        n = A.shape[1]
        floor = max(float(S[0]) * 1e-6, 1e-12)
        keep = S > floor
        coeff = np.zeros(n)
        coeff[:k][keep] = (U.T @ omega)[:k][keep] / S[keep]
        prior_v = Vt.T @ prior  # coordinates of prior in the V basis
        null = np.ones(n, dtype=bool)
        null[:k] = ~keep
        coeff[null] = prior_v[null]
        x = Vt.T @ coeff
        return np.clip(x, -self.qdot_limit_rad_s, self.qdot_limit_rad_s)

    def _specific_force_dir(self, q: np.ndarray, name: str) -> np.ndarray:
        """Predicted accelerometer direction at rest (specific force = -g)."""
        entry = self._imu_by_name[name]
        R_wb = self.kin.body_pose(q, entry["body"])[:3, :3]
        v = entry["R_sb"].T @ (R_wb.T @ (-self._g))
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else v

    def _quasi_static_gate(
        self, accel: Optional[np.ndarray], gyro: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        """Per-sensor quasi-static gate: accel is a gravity direction only
        when its norm matches g and this sensor's own gyro is slow."""
        if accel is None:
            return None
        g = float(np.linalg.norm(self._g))
        if abs(float(np.linalg.norm(accel)) - g) > self.accel_gate_frac * g:
            return None  # dynamic linear acceleration: do NOT treat as gravity
        if gyro is not None and float(np.linalg.norm(gyro)) > self.gyro_gate_rad_s:
            return None  # this sensor rotates too fast for a gravity update
        n = float(np.linalg.norm(accel))
        return accel / n if n > 1e-9 else None

    # ------------------------------------------------------------------ #
    # propagation / qdot bookkeeping
    # ------------------------------------------------------------------ #
    def _update_qdot(
        self,
        q: np.ndarray,
        fd: Optional[np.ndarray],
        gyro_packets: Sequence[Dict[str, Any]],
    ) -> None:
        if gyro_packets:
            prior = fd if fd is not None else self._qdot
            self._qdot = self._qdot_from_gyro(q, gyro_packets, prior)
            return
        if fd is not None:
            a = self.qdot_lowpass_alpha
            self._qdot = np.clip(
                a * fd + (1.0 - a) * self._qdot,
                -self.qdot_limit_rad_s,
                self.qdot_limit_rad_s,
            )

    def _pnp_joint_covariance(self, sol, active) -> np.ndarray:
        """Propagate the current ID0 PnP's pixel uncertainty into the joint solve."""
        if self._extr_source != "pnp":
            return np.zeros((self._n, self._n))
        board = self.marker_corners_world(np.zeros(self._n), 0)
        _, board_jac = cv2.projectPoints(board, self._rvec, self._tvec, self._K, self._dist)
        J0 = board_jac[:, :6] / self.pixel_sigma
        _, singular, Vt = np.linalg.svd(J0, full_matrices=False)
        camera_variances = np.full(6, 1e6)
        observed = singular > max(1e-6, singular[0]*1e-8)
        camera_variances[observed] = 1. / np.square(singular[observed])
        camera_covariance = (Vt.T * camera_variances) @ Vt
        Jcamera = np.zeros((len(sol.fun), 6))
        row = 0
        for marker, _ in active:
            world = self.marker_corners_world(sol.x, marker)
            _, jac = cv2.projectPoints(world, self._rvec, self._tvec, self._K, self._dist)
            Jcamera[row:row+8] = -jac[:, :6] / self.pixel_sigma
            row += 8
        sensitivity = -np.linalg.pinv(sol.jac, rcond=1e-8) @ Jcamera
        return sensitivity @ camera_covariance @ sensitivity.T

    def _propagate(
        self,
        dt: Optional[float],
        gyro_packets: Sequence[Dict[str, Any]],
        notes: List[str],
    ) -> None:
        if gyro_packets:
            self._qdot = self._qdot_from_gyro(
                self._q, gyro_packets, self._qdot
            )
        if dt is not None:
            q_new = self._q + self._qdot * dt
            clipped = np.any(q_new < self._q_lo) or np.any(q_new > self._q_hi)
            self._q = np.clip(q_new, self._q_lo, self._q_hi)
            if clipped:
                notes.append("propagation_clipped_to_range")

    def _step_dt(self, timestamp_s: Optional[float], notes: List[str]) -> Optional[float]:
        if timestamp_s is None:
            return None
        ts = float(timestamp_s)
        dt = None if self._t_prev is None else ts - self._t_prev
        self._t_prev = ts
        if dt is not None and (dt <= 0.0 or dt > 0.5):
            notes.append(f"dt_skipped:{dt:.3f}s")
            return None
        return dt

    # ------------------------------------------------------------------ #
    # output packing
    # ------------------------------------------------------------------ #
    def _pack(
        self,
        status: str,
        known_vis: List[int],
        pixel_rmse: Optional[float],
        notes: List[str],
        n_used: int,
        dt: Optional[float],
        imu_packets: Sequence[Dict[str, Any]],
        obs_rank: Optional[int],
        obs_sv_min: Optional[float],
    ) -> Dict[str, Any]:
        return {
            "q_rad": [float(v) for v in self._q],
            "qdot_rad_s": [float(v) for v in self._qdot],
            "status": status,
            "observed_ids": [int(i) for i in known_vis],
            "pixel_rmse": None if pixel_rmse is None else float(pixel_rmse),
            "vision_covariance_rad2": (None if self._vision_covariance is None
                                       else self._vision_covariance.tolist()),
            "camera_calibrated": self._rvec is not None,
            # -- extras for the runner / evaluation -------------------------
            "n_markers_used": int(n_used),
            "obs_rank": obs_rank,
            "obs_sv_min_px_per_rad": obs_sv_min,
            "extrinsic_source": self._extr_source,
            "pnp_rmse_px": self._pnp_rmse,
            "gravity_gate": (any(p["accel_used"] for p in imu_packets)
                             if self.use_imu else None),
            "imu_sensors": {
                p["name"]: {
                    "gyro_used": bool(p["gyro_used"]),
                    "accel_gated_in": bool(p["accel_used"]),
                    "age_s": (None if p["age_s"] is None else float(p["age_s"])),
                    "excluded": p["excluded"],
                }
                for p in imu_packets
            },
            "n_imu_gyro_used": int(sum(1 for p in imu_packets if p["gyro_used"])),
            "dt_s": dt,
            "imu_active": bool(self.use_imu),
            "notes": notes,
        }
