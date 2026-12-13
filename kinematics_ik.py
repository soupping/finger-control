"""4-DOF finger Forward Kinematics (FK) and Damped Least-Squares Inverse Kinematics (IK).

Parses the rigid-body tree from simulation/models/finger.xml directly so FK link
positions, hinge axes, and the spatial tip_tcp Jacobian match MuJoCo to floating-point
precision without touching live MjData state.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

DEFAULT_MJCF_PATH = Path(__file__).resolve().parent / "simulation" / "models" / "finger.xml"
JOINT_NAMES = ("J1", "J2", "J3", "J4")
DEFAULT_CAD_ZERO_DEG = (0.0, 0.0, 0.0, 62.0)
DEFAULT_CAD_SIGNS = (-1, -1, -1, -1)
DEFAULT_IK_BOUNDS_DEG: tuple[tuple[float, float], ...] = (
    (-20.0, 85.0),  # J1 MCP flexion (FWD+)
    (-10.0, 30.0),  # J2 lateral sweep / abduction
    (0.0, 90.0),    # J3 PIP flexion
    (0.0, 80.0),    # J4 DIP flexion
)
DEFAULT_HOME_Q_DEG = (0.0, 0.0, 0.0, 0.0)
DEFAULT_INTERIOR_SEED_Q_DEG = (30.0, 5.0, 35.0, 20.0)


def _quat_to_mat(quat_wxyz: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = quat_wxyz
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=float)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def _axis_angle_to_mat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=float)
    kx, ky, kz = (ax / norm).tolist()
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    v = 1.0 - c
    return np.array([
        [kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s],
        [ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s],
        [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
    ], dtype=float)


def _parse_vec(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not text:
        return default
    return tuple(float(tok) for tok in text.split())


@dataclass(frozen=True)
class _LinkFrame:
    pos: np.ndarray
    rot: np.ndarray
    joint_name: str | None
    axis: np.ndarray | None


@dataclass(frozen=True)
class FKResult:
    """World-frame forward kinematics and spatial Jacobian at tip_tcp."""

    q_deg: tuple[float, float, float, float]
    tip_pos_m: tuple[float, float, float]
    tip_rot_mat: np.ndarray
    joint_positions_m: tuple[tuple[float, float, float], ...]
    jacobian_pos: np.ndarray   # (3, 4) meters / rad (bench_fwd positive)
    jacobian_rot: np.ndarray   # (3, 4) rad / rad
    jacobian_cond: float


@dataclass(frozen=True)
class IKResult:
    """Damped Least-Squares Jacobian IK solution."""

    q_deg: tuple[float, float, float, float]
    fk: FKResult
    target_pos_m: tuple[float, float, float]
    error_m: float
    iterations: int
    converged: bool


class FingerKinematics:
    """Exact 4-DOF serial hinge FK & Damped Least-Squares Jacobian IK from finger.xml."""

    def __init__(
        self,
        mjcf_path: Path = DEFAULT_MJCF_PATH,
        cad_zero_deg: tuple[float, float, float, float] = DEFAULT_CAD_ZERO_DEG,
        cad_signs: tuple[int, int, int, int] = DEFAULT_CAD_SIGNS,
    ):
        self.mjcf_path = Path(mjcf_path)
        self.cad_zero_deg = tuple(float(v) for v in cad_zero_deg[:4])
        self.cad_signs = tuple(1 if int(s) >= 0 else -1 for s in cad_signs[:4])
        self._base_pos, self._base_rot, self._links, self._tip_pos, self._tip_rot = (
            self._load_tree(self.mjcf_path)
        )

    @staticmethod
    def _load_tree(
        mjcf_path: Path,
    ) -> tuple[np.ndarray, np.ndarray, tuple[_LinkFrame, ...], np.ndarray, np.ndarray]:
        root = ET.parse(mjcf_path).getroot()
        worldbody = root.find("worldbody")
        if worldbody is None:
            raise ValueError(f"Missing worldbody in {mjcf_path}")

        base = None
        for body in worldbody.findall("body"):
            if body.get("name") == "base":
                base = body
                break
        if base is None:
            raise ValueError(f"Missing 'base' body in {mjcf_path}")

        base_pos = np.array(_parse_vec(base.get("pos"), (0.0, 0.0, 0.0)), dtype=float)
        base_rot = _quat_to_mat(_parse_vec(base.get("quat"), (1.0, 0.0, 0.0, 0.0)))

        links: list[_LinkFrame] = []
        cur = base
        for expected_body, expected_joint in zip(("link1", "link2", "link3", "link4"), JOINT_NAMES):
            nxt = None
            for child in cur.findall("body"):
                if child.get("name") == expected_body:
                    nxt = child
                    break
            if nxt is None:
                raise ValueError(f"Missing body {expected_body!r} in {mjcf_path}")
            jnt = None
            for cand in nxt.findall("joint"):
                if cand.get("name") == expected_joint:
                    jnt = cand
                    break
            if jnt is None:
                raise ValueError(f"Missing joint {expected_joint!r} in {mjcf_path}")
            pos = np.array(_parse_vec(nxt.get("pos"), (0.0, 0.0, 0.0)), dtype=float)
            rot = _quat_to_mat(_parse_vec(nxt.get("quat"), (1.0, 0.0, 0.0, 0.0)))
            axis = np.array(_parse_vec(jnt.get("axis"), (1.0, 0.0, 0.0)), dtype=float)
            axis = axis / max(1e-12, float(np.linalg.norm(axis)))
            links.append(_LinkFrame(pos=pos, rot=rot, joint_name=expected_joint, axis=axis))
            cur = nxt

        tip = None
        for site in cur.findall("site"):
            if site.get("name") == "tip_tcp":
                tip = site
                break
        if tip is None:
            raise ValueError(f"Missing site 'tip_tcp' on link4 in {mjcf_path}")
        tip_pos = np.array(_parse_vec(tip.get("pos"), (0.0, 0.0, 0.0)), dtype=float)
        tip_rot = _quat_to_mat(_parse_vec(tip.get("quat"), (1.0, 0.0, 0.0, 0.0)))
        return base_pos, base_rot, tuple(links), tip_pos, tip_rot

    def set_alignment(
        self,
        cad_zero_deg: tuple[float, float, float, float],
        cad_signs: tuple[int, int, int, int],
    ) -> None:
        self.cad_zero_deg = tuple(float(v) for v in cad_zero_deg[:4])
        self.cad_signs = tuple(1 if int(s) >= 0 else -1 for s in cad_signs[:4])

    def fk(self, bench_deg: tuple[float, float, float, float]) -> FKResult:
        """Compute exact world tip_tcp pose and spatial Jacobian for bench_fwd degrees."""
        if len(bench_deg) != 4 or not all(math.isfinite(float(v)) for v in bench_deg):
            raise ValueError("bench_deg must be 4 finite angles")

        p = self._base_pos.copy()
        R = self._base_rot.copy()
        joint_pos: list[np.ndarray] = []
        joint_axes: list[np.ndarray] = []

        for idx, link in enumerate(self._links):
            p = p + R @ link.pos
            R = R @ link.rot
            assert link.axis is not None
            q_cad = math.radians(self.cad_zero_deg[idx]) + self.cad_signs[idx] * math.radians(
                float(bench_deg[idx])
            )
            axis_world = R @ link.axis
            joint_pos.append(p.copy())
            # Sign Jacobian column wrt positive bench_fwd radians.
            joint_axes.append(float(self.cad_signs[idx]) * axis_world)
            R = R @ _axis_angle_to_mat(link.axis, q_cad)

        tip_p = p + R @ self._tip_pos
        tip_R = R @ self._tip_rot

        J_pos = np.zeros((3, 4), dtype=float)
        J_rot = np.zeros((3, 4), dtype=float)
        for idx in range(4):
            w = joint_axes[idx]
            J_pos[:, idx] = np.cross(w, tip_p - joint_pos[idx])
            J_rot[:, idx] = w

        svals = np.linalg.svd(J_pos, compute_uv=False)
        cond = float(svals[0] / max(1e-9, svals[-1])) if len(svals) else math.inf
        return FKResult(
            q_deg=(float(bench_deg[0]), float(bench_deg[1]), float(bench_deg[2]), float(bench_deg[3])),
            tip_pos_m=(float(tip_p[0]), float(tip_p[1]), float(tip_p[2])),
            tip_rot_mat=tip_R,
            joint_positions_m=tuple((float(jp[0]), float(jp[1]), float(jp[2])) for jp in joint_pos),
            jacobian_pos=J_pos,
            jacobian_rot=J_rot,
            jacobian_cond=cond,
        )

    def solve_ik(
        self,
        target_pos_m: tuple[float, float, float],
        q_init_deg: tuple[float, float, float, float] = DEFAULT_HOME_Q_DEG,
        bounds_deg: tuple[tuple[float, float], ...] = DEFAULT_IK_BOUNDS_DEG,
        *,
        max_iters: int = 40,
        tol_m: float = 0.0005,
        damping: float = 0.015,
        nullspace_gain: float = 0.08,
        pref_q_deg: tuple[float, float, float, float] = DEFAULT_HOME_Q_DEG,
    ) -> IKResult:
        """Solve 3D position IK via Damped Least-Squares + nullspace posture regularization."""
        if len(target_pos_m) != 3 or not all(math.isfinite(float(v)) for v in target_pos_m):
            raise ValueError("target_pos_m must be 3 finite coordinates")
        target = np.array([float(v) for v in target_pos_m], dtype=float)
        pref = np.array([float(v) for v in pref_q_deg], dtype=float)
        lo = np.array([float(b[0]) for b in bounds_deg], dtype=float)
        hi = np.array([float(b[1]) for b in bounds_deg], dtype=float)
        lam2 = float(damping) ** 2
        eye3 = np.eye(3, dtype=float)
        eye4 = np.eye(4, dtype=float)

        def _run_dls(seed_deg: tuple[float, float, float, float]) -> IKResult:
            q = np.clip(np.array([float(v) for v in seed_deg], dtype=float), lo, hi)
            fk_res = self.fk(tuple(q.tolist()))
            err = float(np.linalg.norm(target - np.array(fk_res.tip_pos_m)))
            iters = 0
            for it in range(1, max_iters + 1):
                iters = it
                if err <= tol_m:
                    break
                e_vec = target - np.array(fk_res.tip_pos_m, dtype=float)
                J = fk_res.jacobian_pos
                JJt = J @ J.T + lam2 * eye3
                pinv_J = J.T @ np.linalg.inv(JJt)
                dq_rad = pinv_J @ e_vec
                if nullspace_gain > 0.0:
                    N = eye4 - pinv_J @ J
                    dq_rad = dq_rad + nullspace_gain * (N @ np.radians(pref - q))
                dq_deg = np.degrees(dq_rad)
                max_step = float(np.max(np.abs(dq_deg)))
                if max_step > 18.0:
                    dq_deg = dq_deg * (18.0 / max_step)
                q_next = np.clip(q + dq_deg, lo, hi)
                fk_next = self.fk(tuple(q_next.tolist()))
                err_next = float(np.linalg.norm(target - np.array(fk_next.tip_pos_m)))
                if err_next > err + 1e-4:
                    q_half = np.clip(q + 0.4 * dq_deg, lo, hi)
                    fk_half = self.fk(tuple(q_half.tolist()))
                    err_half = float(np.linalg.norm(target - np.array(fk_half.tip_pos_m)))
                    if err_half < err_next:
                        q_next, fk_next, err_next = q_half, fk_half, err_half
                step_moved = float(np.max(np.abs(q_next - q)))
                q, fk_res, err = q_next, fk_next, err_next
                if step_moved < 1e-4:
                    break
            return IKResult(
                q_deg=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
                fk=fk_res,
                target_pos_m=(float(target[0]), float(target[1]), float(target[2])),
                error_m=err,
                iterations=iters,
                converged=err <= max(tol_m * 3.0, 0.002),
            )

        best = _run_dls(q_init_deg)
        # Escape the straight-arm boundary singularity when J3/J4 start near 0 deg.
        if not best.converged:
            alt = _run_dls(DEFAULT_INTERIOR_SEED_Q_DEG)
            if alt.error_m < best.error_m:
                return alt
        return best


def phone_spherical_target(
    kin: FingerKinematics,
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float = 0.0,
    *,
    home_q_deg: tuple[float, float, float, float] = DEFAULT_HOME_Q_DEG,
) -> tuple[float, float, float]:
    """Map relative phone rotation (deg) onto a spherical shell around the MCP knuckle.

    - Pitch tilts forward/back (curling/extending finger along sagittal arc).
    - Yaw (or roll fallback) sweeps laterally left/right within safe ABD reach.
    - Roll optionally modulates spherical reach radius gently (+/- 22 mm).
    """
    home_fk = kin.fk(home_q_deg)
    mcp = np.array(home_fk.joint_positions_m[0], dtype=float)
    tip0 = np.array(home_fk.tip_pos_m, dtype=float)
    radial0 = tip0 - mcp
    base_radius = float(np.linalg.norm(radial0))

    # Clamp orientation excursion inside upright-zero spherical workspace
    p_rad = math.radians(max(-18.0, min(65.0, float(pitch_deg))))
    y_rad = math.radians(max(-10.0, min(24.0, float(yaw_deg))))
    curl_shrink = 0.18 * max(0.0, math.sin(p_rad))
    roll_shrink = 0.08 * max(0.0, float(roll_deg) / 45.0)
    radius = max(0.065, min(base_radius, base_radius * (1.0 - curl_shrink - roll_shrink)))

    # Rotate home radial vector around world X (sagittal pitch) then Z (lateral sweep).
    rot_pitch = _axis_angle_to_mat(np.array([1.0, 0.0, 0.0]), -p_rad)
    rot_yaw = _axis_angle_to_mat(np.array([0.0, 0.0, 1.0]), y_rad)
    unit_dir = radial0 / max(1e-9, base_radius)
    target = mcp + radius * (rot_yaw @ (rot_pitch @ unit_dir))
    return (float(target[0]), float(target[1]), float(target[2]))


def workspace_trajectory_target(
    kin: FingerKinematics,
    pattern: str,
    phase_s: float,
    *,
    home_q_deg: tuple[float, float, float, float] = DEFAULT_INTERIOR_SEED_Q_DEG,
) -> tuple[float, float, float]:
    """Generate smooth reachable 3D trajectories ('circle' or 'figure8') in MuJoCo."""
    home_fk = kin.fk(home_q_deg)
    mcp = np.array(home_fk.joint_positions_m[0], dtype=float)
    center = np.array(home_fk.tip_pos_m, dtype=float)
    u_r = center - mcp
    u_r = u_r / max(1e-9, float(np.linalg.norm(u_r)))
    # Build orthonormal (u_lat, u_sag) tangent basis around the finger's curved shell.
    ex = np.array([1.0, 0.0, 0.0], dtype=float)
    u_sag = np.cross(ex, u_r)
    u_sag = u_sag / max(1e-9, float(np.linalg.norm(u_sag)))
    u_lat = np.cross(u_r, u_sag)
    u_lat = u_lat / max(1e-9, float(np.linalg.norm(u_lat)))

    w = 1.6 * float(phase_s)
    if pattern == "circle":
        d_lat = 0.014 * math.sin(w)
        d_sag = 0.022 * math.cos(w)
        d_rad = -0.006 * (1.0 - math.cos(w))
    elif pattern == "figure8":
        d_lat = 0.015 * math.sin(w)
        d_sag = 0.020 * math.sin(2.0 * w)
        d_rad = -0.005 * (1.0 - math.cos(2.0 * w))
    else:
        d_lat = d_sag = d_rad = 0.0
    target = center + d_lat * u_lat + d_sag * u_sag + d_rad * u_r
    return (float(target[0]), float(target[1]), float(target[2]))
