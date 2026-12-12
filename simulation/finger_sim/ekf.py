"""Joint-space EKF fusing a monocular pose solve with 4x6-axis IMUs.

State (n = 4 joints, m = number of IMU channels)::

    x = [ q (n) | qdot (n) | b_0..b_{m-1} (3 each) ]

* ``q``    joint angles in manifest order (rad)
* ``qdot`` joint velocities (rad/s)
* ``b_i``  gyro bias of sensor ``i`` in its own sensor frame (rad/s)

Why an EKF instead of the previous "solve q from pixels, then estimate qdot"
cascade
------------------------------------------------------------------------
The cascade is not a probabilistic fusion: a bad frame can jump the state,
and gyro propagation is not corrected by its own innovation.  This filter

* predicts with a random-walk motion model between measurements,
* applies each admitted gyro as a gated 3-D measurement
  ``omega_sensor = R_bs^T R_wb^T J_w(q) qdot + bias`` (observability comes
  from stacking sensors on different links through the shared Pinocchio
  Jacobians),
* applies gated accelerometer gravity-direction updates only when the sensor
  is quasi-static,
* applies the robust vision solve as a 4-D joint measurement with its
  converged covariance.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .kinematics import Kinematics

__all__ = ["ImuAssignment", "JointEkf"]


class ImuAssignment:
    """One physical IMU channel attached to a body with a calibrated mount.

    ``R_bs`` is the body<-sensor rotation (the rotation part of
    ``T_body_sensor``).  Sensor-frame angular velocity is
    ``R_bs.T @ omega_body``.
    """

    def __init__(self, name: str, body: str, R_bs: Sequence[Sequence[float]],
                 bias: Sequence[float] = (0.0, 0.0, 0.0)):
        self.name = str(name)
        self.body = str(body)
        R = np.asarray(R_bs, dtype=float).reshape(3, 3)
        if not np.all(np.isfinite(R)) or np.linalg.norm(R.T @ R - np.eye(3)) > 1e-6:
            raise ValueError(f"{self.name}: mount rotation must be orthonormal")
        self.R_bs = R
        self.bias = np.asarray(bias, dtype=float).reshape(3)
        if not np.all(np.isfinite(self.bias)):
            raise ValueError(f"{self.name}: bias must be finite")


class JointEkf:
    def __init__(self, manifest: Dict[str, Any], assignments: Sequence[ImuAssignment],
                 **cfg: Any):
        self.kin = Kinematics(manifest)
        self.assignments = list(assignments)
        self.n = len(manifest["joints"])
        self.m = len(self.assignments)
        self.nx = self.n + self.n + 3 * self.m

        ranges = np.asarray([j["range_rad"] for j in manifest["joints"]], dtype=float)
        self.q_lo = ranges[:, 0]
        self.q_hi = ranges[:, 1]
        g = np.asarray(manifest["reference_dynamics"]["gravity_m_s2"],
                       dtype=float).reshape(3)
        self.g = g
        self.g_norm = float(np.linalg.norm(g))

        self.x = np.zeros(self.nx)
        for i, a in enumerate(self.assignments):
            self.x[2 * self.n + 3 * i: 2 * self.n + 3 * i + 3] = a.bias
        # Bias is a slow calibration parameter, not something a few seconds of
        # moving data identifies: with 12 bias states the instantaneous gyro
        # equations are underdetermined, so a free bias eats real joint rate.
        # The camera-based mapping identifies bias while stationary; here it
        # stays fixed unless explicitly requested.
        self.estimate_bias = bool(cfg.get("estimate_bias", False))
        self.P = np.eye(self.nx)
        self.P[:self.n, :self.n] *= 0.25          # ±0.5 rad initial uncertainty
        self.P[self.n:2 * self.n, self.n:2 * self.n] *= 0.25
        for i in range(self.m):
            s = slice(2 * self.n + 3 * i, 2 * self.n + 3 * i + 3)
            sigma = np.radians(3.0) if self.estimate_bias else np.radians(0.01)
            self.P[s, s] *= sigma ** 2

        # process noise (per sqrt-second, converted to per-step variance)
        self.q_noise = float(cfg.get("q_noise_rad_per_sqrt_s", 5e-3))
        self.qdot_noise = float(cfg.get("qdot_noise_rad_s_per_sqrt_s", 0.8))
        self.bias_noise = float(cfg.get("bias_noise_rad_s2_per_sqrt_s", 2e-3))
        self.velocity_decay_per_s = float(cfg.get("velocity_decay_per_s", 0.0))

        # measurement noise
        self.vision_scale = float(cfg.get("vision_scale", 1.5))
        self.vision_gate_chi2 = float(cfg.get("vision_gate_chi2", 25.0))
        self.vision_reset_chi2 = float(cfg.get("vision_reset_chi2", 400.0))
        self.vision_observable_var = float(cfg.get("vision_observable_var", 1e-2))
        self.gyro_sigma = float(cfg.get("gyro_sigma_rad_s", 0.03))
        self.gyro_gate_chi2 = float(cfg.get("gyro_gate_chi2", 16.0))
        self.accel_dir_sigma = float(cfg.get("accel_dir_sigma", 0.05))
        self.accel_gate_chi2 = float(cfg.get("accel_gate_chi2", 16.0))
        self.accel_gate_frac = float(cfg.get("accel_gate_frac", 0.12))
        self.gyro_static_rad_s = float(cfg.get("gyro_static_rad_s", 0.35))
        self.max_cond = float(cfg.get("max_cond", 1e9))

        self.counts = {
            "predict": 0, "vision_ok": 0, "vision_rejected": 0,
            "vision_reset": 0, "gyro_ok": 0, "gyro_rejected": 0,
            "accel_ok": 0, "accel_rejected": 0, "accel_gated_out": 0,
        }
        self.last_vision_ok = False
        self.last_notes: List[str] = []
        self._initialized = False
        self._last_mahal: Optional[float] = None

    # ------------------------------------------------------------------ #
    @property
    def q(self) -> np.ndarray:
        return self.x[:self.n].copy()

    @property
    def qdot(self) -> np.ndarray:
        return self.x[self.n:2 * self.n].copy()

    @property
    def bias(self) -> np.ndarray:
        return self.x[2 * self.n:].reshape(self.m, 3).copy()

    def reset_from_vision(self, q_meas: Sequence[float], cov: np.ndarray) -> None:
        q = np.asarray(q_meas, dtype=float).reshape(self.n)
        self.x[:self.n] = np.clip(q, self.q_lo, self.q_hi)
        self.x[self.n:2 * self.n] = 0.0
        self.P[:self.n, :self.n] = np.asarray(cov, dtype=float) * self.vision_scale
        self.P[self.n:2 * self.n, self.n:2 * self.n] = np.eye(self.n) * 0.25
        self._initialized = True
        self.counts["vision_reset"] += 1

    def predict(self, dt: float) -> None:
        if dt is None or dt <= 0.0 or not np.isfinite(dt):
            return
        x = self.x
        n = self.n
        x[:n] += x[n:2 * n] * dt
        if self.velocity_decay_per_s > 0.0:
            x[n:2 * n] *= max(0.0, 1.0 - self.velocity_decay_per_s * dt)
        clipped = np.any(x[:n] < self.q_lo) or np.any(x[:n] > self.q_hi)
        x[:n] = np.clip(x[:n], self.q_lo, self.q_hi)
        if clipped:
            # Hitting the software bound is not a measurement: report it and
            # keep the filter from building up velocity into the wall.
            x[n:2 * n] = 0.0
            self.last_notes.append("ekf_propagation_clipped")

        F = np.eye(self.nx)
        F[:n, n:2 * n] = np.eye(n) * dt
        Q = np.zeros(self.nx)
        Q[:n] = (self.q_noise ** 2) * dt
        Q[n:2 * n] = (self.qdot_noise ** 2) * dt
        if self.estimate_bias:
            for i in range(self.m):
                s = slice(2 * n + 3 * i, 2 * n + 3 * i + 3)
                Q[s] = (self.bias_noise ** 2) * dt
        self.P = F @ self.P @ F.T + np.diag(Q)
        self._symmetrize()
        self.counts["predict"] += 1

    # ------------------------------------------------------------------ #
    def update_imu(self, packets: Sequence[Dict[str, Any]]) -> None:
        """Apply admitted sensor packets (``gyro`` and optional ``gate``)."""
        by_name = {a.name: i for i, a in enumerate(self.assignments)}
        for p in packets:
            idx = by_name.get(str(p.get("name")))
            if idx is None:
                continue
            gyro = p.get("gyro")
            if gyro is not None:
                self._update_gyro(idx, np.asarray(gyro, dtype=float).reshape(3))
            gate = p.get("gate")
            if gate is not None:
                self._update_accel(idx, np.asarray(gate, dtype=float).reshape(3))

    def _update_gyro(self, idx: int, z: np.ndarray) -> None:
        a = self.assignments[idx]
        q = self.x[:self.n]
        qdot = self.x[self.n:2 * self.n]
        try:
            J_sensor = self._sensor_gyro_map(q, a)
        except Exception:  # pragma: no cover - kinematics contract
            return
        b = self.x[2 * self.n + 3 * idx: 2 * self.n + 3 * idx + 3]
        h = J_sensor @ qdot + b
        H = np.zeros((3, self.nx))
        H[:, self.n:2 * self.n] = J_sensor
        if self.estimate_bias:
            H[:, 2 * self.n + 3 * idx: 2 * self.n + 3 * idx + 3] = np.eye(3)
        # d h / d q via central differences (J depends on q only through R_wb)
        eps = 1e-5
        for j in range(self.n):
            dq = np.zeros(self.n)
            dq[j] = eps
            Jp = self._sensor_gyro_map(np.clip(q + dq, self.q_lo, self.q_hi), a)
            Jm = self._sensor_gyro_map(np.clip(q - dq, self.q_lo, self.q_hi), a)
            H[:, j] = ((Jp - Jm) / (2.0 * eps)) @ qdot
        R = np.eye(3) * (self.gyro_sigma ** 2)
        self._apply(z, h, H, R, gate=self.gyro_gate_chi2,
                    ok_key="gyro_ok", rej_key="gyro_rejected")

    def _update_accel(self, idx: int, z: np.ndarray) -> None:
        """Quasi-static gravity direction update.

        The caller already gates the packet (norm near g, slow own gyro); this
        repeats the norm/rotation sanity check because a measurement path must
        never trust an unchecked input.
        """
        a = self.assignments[idx]
        q = self.x[:self.n]
        try:
            h = self._specific_force_dir(q, a)
        except Exception:  # pragma: no cover
            return
        zn = z / max(float(np.linalg.norm(z)), 1e-9)
        if float(np.linalg.norm(zn - h)) > 0.35:  # >20 deg disagreement
            self.counts["accel_rejected"] += 1
            return
        H = np.zeros((3, self.nx))
        eps = 1e-5
        for j in range(self.n):
            dq = np.zeros(self.n)
            dq[j] = eps
            hp = self._specific_force_dir(np.clip(q + dq, self.q_lo, self.q_hi), a)
            hm = self._specific_force_dir(np.clip(q - dq, self.q_lo, self.q_hi), a)
            H[:, j] = (hp - hm) / (2.0 * eps)
        R = np.eye(3) * (self.accel_dir_sigma ** 2)
        self._apply(zn, h, H, R, gate=self.accel_gate_chi2,
                    ok_key="accel_ok", rej_key="accel_rejected")

    # ------------------------------------------------------------------ #
    def update_vision(self, q_meas: Sequence[float], cov: np.ndarray,
                      obs_rank: Optional[int] = None) -> bool:
        """Apply the robust joint solve; returns True when accepted."""
        n = self.n
        z = np.asarray(q_meas, dtype=float).reshape(n)
        if not np.all(np.isfinite(z)):
            self.counts["vision_rejected"] += 1
            self.last_vision_ok = False
            return False
        R = np.asarray(cov, dtype=float).reshape(n, n) * (self.vision_scale ** 2)
        # numerical floor: the solver's covariance can be singular in an
        # unobservable direction; pinv-derived numbers can also be enormous.
        R = np.nan_to_num(R, nan=1.0, posinf=1.0, neginf=1.0)
        w = np.linalg.eigvalsh(0.5 * (R + R.T))
        if w[0] < 1e-10:
            R = R + np.eye(n) * 1e-8
        H = np.zeros((n, self.nx))
        H[:, :n] = np.eye(n)
        if not self._initialized:
            self.reset_from_vision(z, R / (self.vision_scale ** 2))
            self.last_vision_ok = True
            return True
        # Only update directions the vision solve actually observed.  The
        # solver's covariance has a capped (large) variance in the nullspace;
        # without this projection those directions would still receive a tiny
        # fictitious correction, dragging joints that no visible marker
        # constrains.
        w, V = np.linalg.eigh(0.5 * (R + R.T))
        observable = w < self.vision_observable_var
        if not np.any(observable):
            self.counts["vision_rejected"] += 1
            self.last_vision_ok = False
            return False
        Vg = V[:, observable]
        Hp = Vg.T @ H
        Rp = Vg.T @ R @ Vg
        y = Vg.T @ (z - self.x[:n])
        S = Hp @ self.P @ Hp.T + Rp
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            Sinv = np.linalg.pinv(S)
        mahal = float(y @ Sinv @ y)
        self._last_mahal = mahal
        if not np.isfinite(mahal) or mahal > self.vision_reset_chi2:
            # A huge jump after a long dropout is a re-lock, not an outlier:
            # reset position (and only position) rather than converge slowly.
            self.reset_from_vision(z, R / (self.vision_scale ** 2))
            self.last_vision_ok = True
            return True
        if mahal > self.vision_gate_chi2:
            self.counts["vision_rejected"] += 1
            self.last_vision_ok = False
            return False
        K = self.P @ Hp.T @ Sinv
        self.x = self.x + K @ y
        IKH = np.eye(self.nx) - K @ Hp
        self.P = IKH @ self.P @ IKH.T + K @ Rp @ K.T
        self._symmetrize()
        self.x[:self.n] = np.clip(self.x[:self.n], self.q_lo, self.q_hi)
        self.counts["vision_ok"] += 1
        self.last_vision_ok = True
        return True

    # ------------------------------------------------------------------ #
    def _apply(self, z: np.ndarray, h: np.ndarray, H: np.ndarray,
               R: np.ndarray, gate: Optional[float], ok_key: str,
               rej_key: str, already_gated: bool = False) -> None:
        y = np.asarray(z, dtype=float) - np.asarray(h, dtype=float)
        if not np.all(np.isfinite(y)):
            self.counts[rej_key] += 1
            return
        S = H @ self.P @ H.T + R
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            Sinv = np.linalg.pinv(S)
        if gate is not None and not already_gated:
            mahal = float(y @ Sinv @ y)
            if not np.isfinite(mahal) or mahal > gate:
                self.counts[rej_key] += 1
                return
        K = self.P @ H.T @ Sinv
        self.x = self.x + K @ y
        IKH = np.eye(self.nx) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T  # Joseph form
        self._symmetrize()
        self.x[:self.n] = np.clip(self.x[:self.n], self.q_lo, self.q_hi)
        self.counts[ok_key] += 1

    def _symmetrize(self) -> None:
        self.P = 0.5 * (self.P + self.P.T)
        # keep the filter numerically sane without hiding a real failure
        d = np.diag(self.P)
        if np.any(~np.isfinite(d)) or np.any(d < 0):
            self.P = np.eye(self.nx) * 0.25

    # ------------------------------------------------------------------ #
    def _sensor_gyro_map(self, q: np.ndarray, a: ImuAssignment) -> np.ndarray:
        J_world = np.asarray(self.kin.angular_jacobian(q, a.body), dtype=float)
        R_wb = self.kin.body_pose(q, a.body)[:3, :3]
        return a.R_bs.T @ R_wb.T @ J_world

    def _specific_force_dir(self, q: np.ndarray, a: ImuAssignment) -> np.ndarray:
        R_wb = self.kin.body_pose(q, a.body)[:3, :3]
        v = a.R_bs.T @ (R_wb.T @ (-self.g))
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else v

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "counts": dict(self.counts),
            "last_vision_mahalanobis": self._last_mahal,
            "bias_rad_s": {
                a.name: [float(v) for v in self.bias[i]]
                for i, a in enumerate(self.assignments)
            },
            "q_sigma_rad": [float(v) for v in np.sqrt(np.maximum(
                np.diag(self.P)[:self.n], 0.0))],
            "qdot_sigma_rad_s": [float(v) for v in np.sqrt(np.maximum(
                np.diag(self.P)[self.n:2 * self.n], 0.0))],
            "notes": list(self.last_notes),
        }
