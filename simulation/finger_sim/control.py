"""Pulse control and Cartesian position IK utilities for the virtual finger simulation.

Uses ``finger_sim.kinematics.Kinematics`` for FK/Jacobians and provides
``Observation``, ``PulseCommand``, ``PulseScheduler``, ``PulseController``, and ``PositionIK``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

__all__ = [
    "Observation",
    "PulseCommand",
    "PulseScheduler",
    "PulseController",
    "IKResult",
    "PositionIK",
    "joint_ranges_rad",
]


def _require(mapping, key, context):
    if not isinstance(mapping, dict) or key not in mapping:
        raise KeyError(
            f"manifest is missing '{key}' ({context}); model/manifest "
            "contract violated"
        )
    return mapping[key]


def joint_ranges_rad(manifest):
    joints = _require(manifest, "joints", "joint list")
    if len(joints) != 4:
        raise ValueError(f"expected 4 manifest joints, got {len(joints)}")
    return np.asarray(
        [_require(j, "range_rad", f"joints[{i}]") for i, j in enumerate(joints)],
        dtype=float,
    )


# --------------------------------------------------------------------- pulses


@dataclass
class Observation:
    """One estimate packet; the only feedback channel to PulseController.

    Built from a perception pipeline output (pixels + IMU only).  ``status``
    follows the estimator vocabulary ("tracked"/"predicted"/"uninitialized");
    ``obs_rank`` is the estimator's observability rank (4 = fully observable)
    or None.  No truth fields exist by construction.
    """

    q_rad: np.ndarray
    qdot_rad_s: np.ndarray
    timestamp_s: float
    status: str
    camera_calibrated: bool
    obs_rank: int | None

    def __post_init__(self):
        self.q_rad = np.asarray(self.q_rad, dtype=float).reshape(-1)
        self.qdot_rad_s = np.asarray(self.qdot_rad_s, dtype=float).reshape(-1)
        if self.q_rad.size != 4 or self.qdot_rad_s.size != 4:
            raise ValueError(
                "Observation q_rad/qdot_rad_s must each hold 4 joint values"
            )
        self.timestamp_s = float(self.timestamp_s)
        self.status = str(self.status)
        self.camera_calibrated = bool(self.camera_calibrated)


@dataclass
class PulseCommand:
    """One timed pulse in its owner's zero-based slot space (0..3).

    Goal/mount-calibration schedulers use logical joint slots; motor
    identification uses raw electrical channel slots. The routing boundary
    makes that distinction explicit. Direction is electrical +1/-1 and
    duration is energised seconds, NOT an angle or velocity target.
    """

    command_id: int
    motor: int
    direction: int
    duration_s: float


class PulseScheduler:
    """Firmware-faithful single-pulse arbiter in the physics clock.

    Semantics (match motion_core/protocol): at most ONE outstanding pulse;
    ``start`` while busy is rejected (no queue); a running pulse cannot be
    preempted except by an explicit whole-plant ``stop``; expiry happens at
    ``start + duration`` on the physics clock with at most one physics-step
    lateness.  No observation input is needed for expiry and no joint
    position is ever read.
    """

    def __init__(self, config):
        if not isinstance(config, dict):
            raise ValueError("PulseScheduler config must be the pulse_control dict")
        for key in ("min_pulse_s", "max_pulse_s"):
            if key not in config:
                raise ValueError(f"pulse_control config is missing '{key}'")
        self.min_pulse_s = float(config["min_pulse_s"])
        self.max_pulse_s = float(config["max_pulse_s"])
        if not (self.min_pulse_s > 0.0):
            raise ValueError("min_pulse_s must be positive")
        if self.max_pulse_s < self.min_pulse_s:
            raise ValueError("max_pulse_s must be >= min_pulse_s")
        self._active = None
        self._deadline_s = None
        self.last_stop_s = float("-inf")
        self.events = []

    @property
    def active(self):
        """Currently outstanding PulseCommand or None."""
        return self._active

    @property
    def directions(self):
        """Signed electrical drive per motor (4,), zero when stopped.

        This is the ONLY plant-facing output; the caller scales it by the
        fixed reference torque and writes it to ``data.ctrl``.
        """
        out = np.zeros(4, dtype=float)
        if self._active is not None:
            out[int(self._active.motor)] = float(self._active.direction)
        return out

    def remaining_s(self, now_s):
        """Energised time still left on the active pulse (0 when idle)."""
        if self._active is None:
            return 0.0
        return max(0.0, self._deadline_s - float(now_s))

    def start(self, command, now_s):
        """Arm the single pulse.  Returns False (and records the rejection)
        when busy or when the command is invalid/out of configured bounds."""
        now_s = float(now_s)
        if not isinstance(command, PulseCommand):
            raise TypeError("start expects a PulseCommand")
        if not (0 <= int(command.motor) <= 3):
            self._record({"type": "rejected", "time_s": now_s, "reason": "motor_range",
                          "motor": int(command.motor)})
            return False
        if int(command.direction) not in (1, -1):
            self._record({"type": "rejected", "time_s": now_s, "reason": "direction_range",
                          "direction": int(command.direction)})
            return False
        duration = float(command.duration_s)
        eps = 1e-9
        if not math.isfinite(duration) or not (
            self.min_pulse_s - eps <= duration <= self.max_pulse_s + eps
        ):
            self._record({"type": "rejected", "time_s": now_s, "reason": "duration_range",
                          "duration_s": duration})
            return False
        if self._active is not None:
            self._record({"type": "rejected", "time_s": now_s, "reason": "busy",
                          "command_id": int(command.command_id),
                          "active_command_id": int(self._active.command_id)})
            return False
        self._active = PulseCommand(int(command.command_id), int(command.motor),
                                    int(command.direction), duration)
        self._deadline_s = now_s + duration
        self._record({"type": "start", "time_s": now_s,
                      "command_id": int(command.command_id),
                      "motor": int(command.motor),
                      "direction": int(command.direction),
                      "duration_s": duration, "deadline_s": self._deadline_s})
        return True

    def tick(self, now_s):
        """Expire the pulse at its deadline (<= one physics step late)."""
        now_s = float(now_s)
        if self._active is not None and now_s >= self._deadline_s - 1e-9:
            cmd = self._active
            deadline = self._deadline_s
            self._active = None
            self._deadline_s = None
            self.last_stop_s = now_s
            self._record({"type": "expire", "time_s": now_s,
                          "command_id": int(cmd.command_id), "motor": int(cmd.motor),
                          "direction": int(cmd.direction), "duration_s": cmd.duration_s,
                          "deadline_s": deadline, "late_s": max(0.0, now_s - deadline)})

    def stop(self, now_s, reason):
        """Whole-plant stop: cancel the outstanding pulse, if any.

        Returns True when a running pulse was cancelled (``last_stop_s`` is
        updated to the actual stop time); False when nothing was running.
        """
        now_s = float(now_s)
        if self._active is None:
            self._record({"type": "stop_idle", "time_s": now_s, "reason": str(reason)})
            return False
        cmd = self._active
        self._active = None
        self._deadline_s = None
        self.last_stop_s = now_s
        self._record({"type": "cancel", "time_s": now_s,
                      "command_id": int(cmd.command_id), "motor": int(cmd.motor),
                      "direction": int(cmd.direction), "reason": str(reason)})
        return True

    def _record(self, event):
        self.events.append(event)


# ----------------------------------------------------------------- controller


def _cfg(config, key):
    if not isinstance(config, dict) or key not in config:
        raise ValueError(f"pulse_control config is missing '{key}'")
    return config[key]


def _array4(values, name):
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        arr = np.full(4, float(arr))
    if arr.shape != (4,):
        raise ValueError(f"{name} must be a scalar or 4 values, got shape {arr.shape}")
    return arr


class PulseController:
    """Timed-pulse goal regulator over estimated joint angles.

    Feedback contract: consumes only :class:`Observation` packets (estimator
    output); it never sees MjData/MjModel, qpos/qvel or any truth.  Output
    contract: through :class:`PulseScheduler` it issues at most one
    direction+duration pulse at a time and holds no internal position or
    velocity servo reference -- the only stored setpoint is the user goal
    itself.  Importable without MuJoCo.

    Behaviour (per shared contract):
    - Any motion requires the latest frame to be ``tracked``, camera
      calibrated, ``obs_rank == 4`` and its age within
      ``[0, max_observation_age_s]``.  Predicted/uninitialized/stale/
      out-of-order packets cancel the active pulse and hold.
    - Motion resumes only after ``required_good_frames`` DISTINCT fresh
      tracked frames; reused packets (same timestamp) never count.
    - After a pulse ends or is cancelled (including goal replacement and
      stop), the controller waits for ``settle_s`` AND a measurement whose
      timestamp is >= last_stop + settle before arming the next pulse.
    - Pulse choice: largest absolute joint error; proportional duration
      ``gain * |err| / nominal_speed`` clipped to
      ``[min_pulse_s, max_pulse_s]``; electrical direction = error sign *
      configured ``direction_signs``.  One joint at a time.
    - Convergence needs ``required_good_frames`` distinct fully-in-tolerance
      frames; the goal is then held and later drift is corrected.
    - ``stop`` latches off and clears the target; only an explicit new
      ``set_target`` re-enables motion.  Exceeding ``goal_timeout_s`` of
      accumulated unconverged time clears the target and exposes an explicit
      timeout (never reported as success).
    """

    def __init__(self, manifest, config):
        ranges = joint_ranges_rad(manifest)
        self.q_min, self.q_max = ranges[:, 0], ranges[:, 1]

        speed = _array4(_cfg(config, "nominal_speed_rad_s"), "nominal_speed_rad_s")
        if np.any(speed <= 0):
            raise ValueError("nominal_speed_rad_s entries must be positive")
        self.nominal_speed = speed
        signs = _array4(_cfg(config, "direction_signs"), "direction_signs")
        if not np.all(np.isin(signs, (-1.0, 1.0))):
            raise ValueError("direction_signs entries must be +1 or -1")
        self.direction_signs = signs.astype(int)
        self.proportional_gain = float(_cfg(config, "proportional_gain"))
        if not (self.proportional_gain > 0):
            raise ValueError("proportional_gain must be positive")
        self.tolerance_rad = float(np.radians(float(_cfg(config, "tolerance_deg"))))
        if not (self.tolerance_rad > 0):
            raise ValueError("tolerance_deg must be positive")
        self.min_pulse_s = float(_cfg(config, "min_pulse_s"))
        self.max_pulse_s = float(_cfg(config, "max_pulse_s"))
        self.settle_s = float(_cfg(config, "settle_s"))
        self.max_observation_age_s = float(_cfg(config, "max_observation_age_s"))
        self.required_good_frames = int(_cfg(config, "required_good_frames"))
        self.goal_timeout_s = float(_cfg(config, "goal_timeout_s"))
        if self.max_observation_age_s <= 0 or self.goal_timeout_s <= 0:
            raise ValueError("max_observation_age_s and goal_timeout_s must be positive")
        if self.required_good_frames < 1 or self.settle_s < 0:
            raise ValueError("required_good_frames must be >= 1, settle_s >= 0")

        self.scheduler = PulseScheduler(config)
        self.events = []
        self.counts = {
            "pulses_issued": 0,
            "observation_invalid": 0,
            "duplicate_frames": 0,
            "pulses_blocked_gates": 0,
        }

        self.state = "idle"  # idle | seeking | converged | timeout
        self._target = None
        self._error = None
        self._obs = None
        self._last_obs_stamp = None
        self._fresh_frames = 0
        self._in_tol_frames = 0
        self._awaiting_post_pulse = True
        self._invalid_reasons = {}
        self._next_command_id = 1
        self._sched_events_seen = 0
        self._last_tick_s = None
        self._seek_elapsed_s = 0.0

    # ------------------------------------------------------------ setpoints

    @property
    def target_rad(self):
        """Current user goal (copy) or None when cleared."""
        return None if self._target is None else self._target.copy()

    @property
    def error_rad(self):
        """Target minus estimated q from the latest VALID frame (copy), or
        None while no target is set or feedback is invalid/absent."""
        return None if self._error is None else self._error.copy()

    def set_target(self, q_rad, now_s):
        """Set/replace the joint-space goal (rad, manifest order).

        Out-of-software-bounds targets are REJECTED explicitly by raising
        ValueError; user targets are never silently clamped.  A replacement
        cancels the active pulse and requires fresh settled feedback before
        the next motion.
        """
        q = np.asarray(q_rad, dtype=float).reshape(-1)
        if q.shape != (4,):
            raise ValueError(f"target must hold 4 joint angles, got shape {np.shape(q_rad)}")
        if not np.all(np.isfinite(q)):
            raise ValueError("target contains non-finite joint angles")
        bad = [
            i for i in range(4)
            if q[i] < self.q_min[i] - 1e-12 or q[i] > self.q_max[i] + 1e-12
        ]
        if bad:
            detail = ", ".join(
                f"J{i + 1}={np.degrees(q[i]):.3f}deg outside "
                f"[{np.degrees(self.q_min[i]):.3f}, {np.degrees(self.q_max[i]):.3f}]"
                for i in bad
            )
            raise ValueError(f"target outside software joint bounds: {detail}")

        replaced = self._target is not None
        active = self.scheduler.active
        if active is not None:
            self.scheduler.stop(now_s, "goal_replaced")
        self._target = q.copy()
        self._error = None
        self._in_tol_frames = 0
        self._awaiting_post_pulse = True
        self._seek_elapsed_s = 0.0
        self.state = "seeking"
        self._record({"type": "target", "time_s": float(now_s),
                      "target_rad": self._target.tolist(), "replaced": replaced,
                      "canceled_command_id": None if active is None else active.command_id})

    def stop(self, now_s, reason="user_stop"):
        """Latch off: cancel any pulse, clear the goal, wait for an explicit
        new ``set_target``.  Reason is recorded verbatim for the report."""
        active = self.scheduler.active
        self.scheduler.stop(now_s, reason)
        had_target = self._target is not None
        self._target = None
        self._error = None
        self._in_tol_frames = 0
        self._awaiting_post_pulse = True
        self.state = "idle"
        self._record({"type": "stop", "time_s": float(now_s), "reason": str(reason),
                      "had_target": had_target,
                      "canceled_command_id": None if active is None else active.command_id})

    # ----------------------------------------------------------- main update

    def tick(self, now_s, observation=None):
        """Advance one physics step.  Expires the scheduler every tick; folds
        in the latest estimate packet when the caller supplies one (each
        packet must be fed exactly once)."""
        now_s = float(now_s)
        self.scheduler.tick(now_s)
        self._drain_scheduler_events()
        if (self._obs is not None and self._fresh_frames > 0
                and now_s - self._obs.timestamp_s > self.max_observation_age_s):
            self._invalidate(now_s, "stale_observation")
        if observation is not None:
            self._ingest(observation, now_s)
        if (self._target is not None and self.state == "seeking"
                and self._last_tick_s is not None):
            dt = now_s - self._last_tick_s
            if dt > 0.0:
                self._seek_elapsed_s += dt
                if self._seek_elapsed_s > self.goal_timeout_s:
                    self._on_timeout(now_s)
        self._last_tick_s = now_s

    # -------------------------------------------------------------- internals

    def _drain_scheduler_events(self):
        new = self.scheduler.events[self._sched_events_seen:]
        self._sched_events_seen = len(self.scheduler.events)
        for ev in new:
            if ev["type"] in ("expire", "cancel"):
                # A pulse just stopped energising: settle + one measurement
                # stamped >= last_stop + settle before the next pulse.
                self._awaiting_post_pulse = True
                self._in_tol_frames = 0
                self._record({"type": "pulse_ended", "time_s": ev["time_s"],
                              "command_id": ev.get("command_id"), "how": ev["type"],
                              "reason": ev.get("reason")})

    def _ingest(self, obs, now_s):
        stamp = float(obs.timestamp_s)
        if self._last_obs_stamp is not None and stamp <= self._last_obs_stamp:
            if stamp < self._last_obs_stamp:
                self._invalidate(now_s, "out_of_order")
            else:
                # Reused packet (same timestamp): never counts as a new frame.
                self.counts["duplicate_frames"] += 1
            return
        self._last_obs_stamp = stamp
        self._obs = obs

        if obs.status != "tracked":
            self._invalidate(now_s, f"status_{obs.status}")
            return
        if not obs.camera_calibrated:
            self._invalidate(now_s, "camera_not_calibrated")
            return
        if obs.obs_rank is None or int(obs.obs_rank) != 4:
            self._invalidate(now_s, f"partial_observation_rank_{obs.obs_rank}")
            return
        age = now_s - stamp
        if age < 0.0:
            self._invalidate(now_s, "observation_from_future")
            return
        if age > self.max_observation_age_s:
            self._invalidate(now_s, "stale_observation")
            return

        # --- valid fresh tracked frame
        self._fresh_frames += 1
        if stamp >= self.scheduler.last_stop_s + self.settle_s:
            self._awaiting_post_pulse = False
        if self._target is None:
            return

        err = self._target - np.asarray(obs.q_rad, dtype=float)
        self._error = err
        max_abs_err = float(np.max(np.abs(err)))

        if self.state == "converged":
            if max_abs_err > self.tolerance_rad:
                self.state = "seeking"
                self._in_tol_frames = 0
                self._record({"type": "drift", "time_s": now_s,
                              "max_error_rad": max_abs_err})
            return

        j = int(np.argmax(np.abs(err)))
        err_j = float(err[j])
        if abs(err_j) <= self.tolerance_rad:
            if self.scheduler.active is not None:
                self.scheduler.stop(now_s, "goal_in_tolerance")
                self._awaiting_post_pulse = True
                self._in_tol_frames = 0
                return
            if self._awaiting_post_pulse:
                self._in_tol_frames = 0
                return
            self._in_tol_frames += 1
            if self._in_tol_frames >= self.required_good_frames:
                self.state = "converged"
                self._record({"type": "converged", "time_s": now_s,
                              "target_rad": self._target.tolist()})
            return

        self._in_tol_frames = 0
        if not self._may_pulse():
            self.counts["pulses_blocked_gates"] += 1
            return

        duration = float(np.clip(
            self.proportional_gain * abs(err_j) / self.nominal_speed[j],
            self.min_pulse_s, self.max_pulse_s))
        direction = int(np.sign(err_j)) * int(self.direction_signs[j])
        cmd = PulseCommand(self._next_command_id, j, direction, duration)
        self._next_command_id += 1
        if self.scheduler.start(cmd, now_s):
            self.counts["pulses_issued"] += 1
            self._record({"type": "pulse_issued", "time_s": now_s,
                          "command_id": cmd.command_id, "motor": j,
                          "direction": direction, "duration_s": duration,
                          "joint_error_rad": err_j})

    def _may_pulse(self):
        return (
            self.state == "seeking"
            and self._target is not None
            and self.scheduler.active is None
            and self._fresh_frames >= self.required_good_frames
            and not self._awaiting_post_pulse
        )

    def _invalidate(self, now_s, reason):
        self.counts["observation_invalid"] += 1
        self._invalid_reasons[reason] = self._invalid_reasons.get(reason, 0) + 1
        self._fresh_frames = 0
        self._in_tol_frames = 0
        self._error = None
        self._awaiting_post_pulse = True
        if self.state == "converged":
            self.state = "seeking"
        if self.scheduler.active is not None:
            self.scheduler.stop(now_s, f"observation_invalid:{reason}")
        self._record({"type": "observation_invalid", "time_s": float(now_s),
                      "reason": reason})

    def _on_timeout(self, now_s):
        active = self.scheduler.active
        self.scheduler.stop(now_s, "goal_timeout")
        self._target = None
        self._error = None
        self._in_tol_frames = 0
        self._awaiting_post_pulse = True
        self.state = "timeout"
        self._record({"type": "timeout", "time_s": now_s,
                      "seek_elapsed_s": self._seek_elapsed_s,
                      "canceled_command_id": None if active is None else active.command_id})

    def _record(self, event):
        self.events.append(event)

    # -------------------------------------------------------------- reporting

    def snapshot(self):
        """JSON-compatible progress dict (no MuJoCo/truth content)."""
        active = self.scheduler.active
        obs = self._obs
        last_stop = self.scheduler.last_stop_s
        return {
            "state": self.state,
            "target_rad": None if self._target is None else self._target.tolist(),
            "error_rad": None if self._error is None else self._error.tolist(),
            "converged": self.state == "converged",
            "latest_observation": None if obs is None else {
                "timestamp_s": float(obs.timestamp_s),
                "status": obs.status,
                "camera_calibrated": bool(obs.camera_calibrated),
                "obs_rank": None if obs.obs_rank is None else int(obs.obs_rank),
            },
            "gates": {
                "fresh_frames": self._fresh_frames,
                "required_good_frames": self.required_good_frames,
                "in_tolerance_frames": self._in_tol_frames,
                "awaiting_post_pulse": self._awaiting_post_pulse,
            },
            "counts": dict(self.counts),
            "invalid_reasons": dict(self._invalid_reasons),
            "scheduler": {
                "active": None if active is None else {
                    "command_id": int(active.command_id),
                    "motor": int(active.motor),
                    "direction": int(active.direction),
                    "duration_s": float(active.duration_s),
                },
                "last_stop_s": None if not math.isfinite(last_stop) else last_stop,
                "min_pulse_s": self.scheduler.min_pulse_s,
                "max_pulse_s": self.scheduler.max_pulse_s,
            },
            "seek_elapsed_s": self._seek_elapsed_s,
            "goal_timeout_s": self.goal_timeout_s,
            "events_total": len(self.events),
            "last_event": self.events[-1] if self.events else None,
        }


# ------------------------------------------------------------------------- IK


@dataclass
class IKResult:
    q_rad: np.ndarray
    position_error_m: float
    converged: bool
    iterations: int
    message: str


class PositionIK:
    """Bounded 3D position IK (4 joints, redundant) via scipy least_squares.

    Residual vector = [tcp_position(q) - target, w_posture * (q - q_ref)];
    manifest joint limits act as bounds and the weak posture term resolves
    the redundant DOF toward the reference posture.  TCP position and the
    analytic world-frame linear Jacobian come exclusively from the shared
    ``Kinematics`` (``tcp_pose`` / ``tcp_jacobian``, columns in manifest
    joint order).
    """

    def __init__(
        self,
        manifest,
        kinematics,
        tol_m=0.002,
        posture_weight=1e-2,
        max_nfev=300,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
    ):
        self.manifest = manifest
        self.kinematics = kinematics
        for attr in ("tcp_pose", "tcp_jacobian"):
            if not callable(getattr(kinematics, attr, None)):
                raise TypeError(
                    f"kinematics object must expose {attr}(q_rad) "
                    "(shared finger_sim.kinematics.Kinematics)"
                )
        self.tol_m = float(tol_m)
        self.posture_weight = float(posture_weight)
        self.max_nfev = int(max_nfev)
        self.kw = {"xtol": xtol, "ftol": ftol, "gtol": gtol}
        ranges = joint_ranges_rad(manifest)
        self.q_min, self.q_max = ranges[:, 0], ranges[:, 1]

    def tcp_position(self, q_rad):
        return np.asarray(self.kinematics.tcp_pose(q_rad), dtype=float)[:3, 3]

    def solve(self, q0_rad, p_target_m, q_ref_rad=None):
        q0 = np.clip(np.asarray(q0_rad, dtype=float), self.q_min, self.q_max)
        q_ref = q0.copy() if q_ref_rad is None else np.clip(
            np.asarray(q_ref_rad, dtype=float), self.q_min, self.q_max)
        p_target = np.asarray(p_target_m, dtype=float)
        w = self.posture_weight
        posture_block = w * np.eye(len(self.q_min))

        def residual(q):
            pos = self.tcp_position(q) - p_target
            return np.concatenate([pos, w * (q - q_ref)])

        def jacobian(q):
            return np.vstack([np.asarray(self.kinematics.tcp_jacobian(q),
                                         dtype=float), posture_block])

        res = least_squares(
            residual, q0, jac=jacobian, bounds=(self.q_min, self.q_max),
            method="trf", max_nfev=self.max_nfev, **self.kw)
        err = float(np.linalg.norm(self.tcp_position(res.x) - p_target))
        converged = bool(err <= self.tol_m)
        msg = (f"converged after {res.nfev} evaluations, residual {err * 1e3:.3f} mm"
               if converged else
               f"no convergence: best residual {err * 1e3:.3f} mm after "
               f"{res.nfev} evaluations (target possibly outside reach)")
        return IKResult(res.x, err, converged, int(res.nfev), msg)
