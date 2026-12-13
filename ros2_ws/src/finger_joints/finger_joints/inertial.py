"""Fixed-base serial hinge EKF. All gyro/accel samples are in raw MPU axes."""
from collections import deque
from dataclasses import dataclass
import json
from math import atan2, cos, pi, radians, sin

import numpy as np

NS = 1_000_000_000


def wrap(q):
    return (q + pi) % (2 * pi) - pi


def vector(values):
    v = np.asarray(values, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("expected a finite 3-vector")
    return v


def unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        raise ValueError("unobservable vector direction")
    return v / norm


def pulse_axis(trials, joint):
    """Positive electrical direction in raw sensor axes, from signed gyro integrals."""
    signed_axes = {1: [], -1: []}
    for trial in trials:
        sign = trial["command_sign"]
        if (trial["joint"] != joint or sign not in signed_axes or not trial["stop_ack"]
                or trial["modeled_delta_rad"] * sign < .05):
            continue
        start, stop = trial["switch_ns"], trial["stop_ns"]
        samples = [row for row in trial["imu"][f"link{joint}"]
                   if start - 650_000_000 < row["stamp_ns"] < stop + 450_000_000]
        pre = [vector(row["gyro_rad_s"]) for row in samples if row["stamp_ns"] < start - 120_000_000]
        motion = sorted((row["stamp_ns"], vector(row["gyro_rad_s"])) for row in samples
                        if row["stamp_ns"] > start - 30_000_000)
        if len(pre) < 5 or len(motion) < 5:
            continue
        stamps = np.array([stamp - start for stamp, _ in motion]) / NS
        if np.any((np.diff(stamps) <= 0) | (np.diff(stamps) > .09)):
            continue
        gyro = np.stack([gyro for _, gyro in motion]) - np.median(pre, axis=0)
        delta = np.diff(stamps) @ ((gyro[1:] + gyro[:-1]) / 2)
        if np.linalg.norm(delta) >= radians(1):
            signed_axes[sign].append(sign * unit(delta))
    if not all(signed_axes.values()):
        raise ValueError(f"need back-and-forth J{joint} gyro pulses with confirmed STOP")
    forward, reverse = [unit(np.mean(signed_axes[sign], axis=0)) for sign in (1, -1)]
    if forward @ reverse < .92:
        raise ValueError(f"J{joint} gyro axis disagrees between motor directions")
    return unit(forward + reverse)

NAMES = [f'J{i}' for i in range(1, 5)]
MAX_GAP = 120_000_000
# Below this sine, gravity noise is amplified by more than a factor of four.
MIN_LEVER = .25
CLOCK_MAX_OFFSET = 3 * NS
CLOCK_STEP_NS = 60_000_000
CLOCK_TRANSPORT_NS = 5_000_000


class ClockAligner:
    """Align ESP32 frozen-SNTP timestamps to host time while preserving exact dt."""
    def __init__(self, window=24):
        self.recent = deque(maxlen=window)
        self.offset = None

    def align(self, stamp, recv):
        if stamp <= 0 or abs(recv - stamp) > CLOCK_MAX_OFFSET:
            return None, False
        diff = recv - stamp
        self.recent.append(diff)
        if self.offset is None:
            self.offset = diff - CLOCK_TRANSPORT_NS
            return stamp + self.offset, False
        stepped = False
        if len(self.recent) == self.recent.maxlen:
            target = int(np.quantile(self.recent, .1)) - CLOCK_TRANSPORT_NS
            if abs(target - self.offset) > CLOCK_STEP_NS:
                self.offset = target
                self.recent.clear()
                self.recent.append(diff)
                stepped = True
        return stamp + self.offset, stepped


def frame(axis, up):
    normal = unit(np.cross(axis, up))
    return np.column_stack((axis, np.cross(normal, axis), normal))


def skew(a):
    x, y, z = a
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


@dataclass
class Geometry:
    axes: np.ndarray
    up: np.ndarray
    mounts: np.ndarray
    zero_accel: np.ndarray
    zero_gyro: np.ndarray

    def prefix(self, n):
        return Geometry(self.axes[:n], self.up, self.mounts[:n],
                        self.zero_accel[:n], self.zero_gyro[:n])

    @classmethod
    def load(cls, ref, manifest, imu_mount):
        model = json.loads(manifest.read_text())
        links = model['joints']
        if [j['name'] for j in links] != NAMES:
            raise ValueError('Expected ordered CAD hinges J1..J4')
        up = unit(np.asarray(model['world_from_cad'][2][:3], dtype=float))
        # Bench FWD is opposite the positive CAD hinge directions. The
        # electrical polarity used in the archived pulses is not motor_sign.
        axes = np.stack([-unit(vector(j['axis_direction_cad'])) for j in links])
        mount_doc = json.loads(imu_mount.read_text())
        verified = mount_doc.get('schema') == 'finger-imu-mount-verified-1'
        nominal = {c['joint']: np.asarray(c['R_body_sensor'], dtype=float)
                   for c in mount_doc['channels']}
        mounts, accel, gyro = [], [], []
        for i, axis in enumerate(axes, 1):
            folder = ref / f'j{i}'
            row = json.loads((folder / 'zero.json').read_text())['imu'][f'link{i}']
            suffix = '' if i == 2 else 'sensor_'
            g = vector(row[f'gravity_{suffix}m_s2'])
            if not 8 < np.linalg.norm(g) < 11.5:
                raise ValueError(f'Invalid J{i} gravity reference')
            accel.append(g)
            gyro.append(vector(row[f'gyro_bias_{suffix}rad_s']))
            r = nominal[f'J{i}']
            if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) < 0:
                raise ValueError(f'Invalid J{i} mounting rotation')
            if verified:
                mounts.append(r)
            else:
                trials = (json.loads(p.read_text()) for p in sorted(folder.glob('pulse-*.json')))
                raw_axis = (-1 if i <= 2 else 1) * pulse_axis(trials, i)
                # Fit the installed board, not just its nominal CAD orientation:
                # the pulse specifies the hinge; zero gravity resolves roll.
                correction = frame(axis, up) @ frame(r @ raw_axis, r @ g).T
                mounts.append(correction @ r)
        return cls(axes, up, np.stack(mounts), np.stack(accel), np.stack(gyro))


class Synchronizer:
    """Interpolate all four links at the most recent common acquisition time."""
    def __init__(self):
        self.queues = [deque(maxlen=32) for _ in NAMES]
        self.last = -1

    def push(self, i, stamp, sample):
        q = self.queues[i]
        if q and stamp <= q[-1][0]:
            return None
        q.append((stamp, sample))
        # A missing distal sensor does not erase proximal measurements.
        # Never bridge across a broken parent/child pair.
        latest = max(s[-1][0] for s in self.queues if s)
        n = next((j for j, s in enumerate(self.queues)
                  if not s or latest - s[-1][0] > MAX_GAP), len(self.queues))
        if not n:
            return None
        queues = self.queues[:n]
        t = min(s[-1][0] for s in queues)
        if t <= self.last:
            return None
        for s in queues:
            while len(s) > 1 and s[1][0] <= t:
                s.popleft()
            if s[0][0] > t or (s[0][0] < t and s[1][0] - s[0][0] > MAX_GAP):
                return None
        self.last = t
        batch = np.empty((n, 6))
        for j, s in enumerate(queues):
            t0, x = s[0]
            if t0 == t:
                batch[j] = x
            else:
                t1, y = s[1]
                batch[j] = x + (y - x) * ((t - t0) / (t1 - t0))
        return t, batch


class ChainEKF:
    """State = four relative angles and four differential gyro biases.

    All link frames coincide at CAD zero. The hinge vector is invariant
    under its own rotation, so two scalar projections suffice for each rate.
    """
    def __init__(self, geometry):
        self.geo = geometry
        self.cross = np.stack([skew(a) for a in geometry.axes])
        self.square = self.cross @ self.cross
        self.norm = np.linalg.norm(geometry.zero_accel, axis=1)
        self.zero_up = np.einsum('ijk,ik->ij', geometry.mounts, geometry.zero_accel / self.norm[:, None])
        self.n = n = len(geometry.axes)
        self.bias = np.zeros(n)
        self.rate = np.zeros(n)
        self.lever = np.zeros(n)
        self.F = np.eye(2*n)
        self.eye = np.eye(n)
        self.noise = np.radians([.5] * n + [.015] * n) ** 2
        self.zaru = np.eye(n, 2*n, n)
        self.stamp = None
        self._invalidate()

    def _invalidate(self):
        self.angle = np.full(self.n, np.nan)
        self.valid = False
        self.quiet = None
        self.count = 0
        self.status = 'waiting for stationary gravity'
        self.P = np.diag(np.radians([2.] * self.n + [.4] * self.n) ** 2)

    def gravity(self, q):
        """Expected up in each link, with the full chain Jacobian."""
        g = self.geo.up
        predicted = np.empty((self.n, 3))
        jac = np.zeros((self.n, 3, self.n))
        for i, angle in enumerate(q):
            R = np.eye(3) - sin(angle) * self.cross[i] + (1 - cos(angle)) * self.square[i]
            g = R @ g
            predicted[i] = g
            if i:
                jac[i] = R @ jac[i-1]
            jac[i, :, i] = -self.cross[i] @ g
        return predicted, jac.reshape(-1, self.n)

    def _seed(self, up):
        parent = self.geo.up
        seed = np.empty(self.n)
        for i, (axis, child) in enumerate(zip(self.geo.axes, up)):
            p = parent - axis * (axis @ parent)
            c = child - axis * (axis @ child)
            self.lever[i] = min(np.linalg.norm(p), np.linalg.norm(c))
            if self.lever[i] < MIN_LEVER:
                # Weak gravity axis at startup: initialize to 0 rad with wide prior
                # so remaining observable joints start immediately instead of blocking.
                seed[i] = 0.
                self.P[i, i] = radians(30.) ** 2
            else:
                seed[i] = atan2(axis @ np.cross(c, p), p @ c)
            parent = child
        self.angle = seed
        self.valid = True

    def _correct(self, z, H, variance):
        ph = self.P @ H.T
        K = np.linalg.solve(H @ ph + variance * np.eye(len(z)), ph.T).T
        update = K @ z
        self.angle = wrap(self.angle + update[:self.n])
        self.bias += update[self.n:]
        I_KH = np.eye(2*self.n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + variance * K @ K.T

    def step(self, stamp, data):
        if self.stamp is not None and stamp <= self.stamp:
            return
        gap = self.stamp is None or stamp - self.stamp > MAX_GAP
        dt = 0. if gap else (stamp - self.stamp) / NS
        self.stamp = stamp
        accel = data[:, 3:]
        norm = np.linalg.norm(accel, axis=1)
        if not np.isfinite(data).all() or np.any((norm < 3) | (norm > 16)):
            self._invalidate()
            self.status = 'invalid IMU sample'
            return
        if gap:
            self._invalidate()
        w = np.einsum('ijk,ik->ij', self.geo.mounts, data[:, :3] - self.geo.zero_gyro)
        measured = np.einsum('ij,ij->i', self.geo.axes, w)
        measured[1:] -= np.einsum('ij,ij->i', self.geo.axes[1:], w[:-1])
        rate = measured - self.bias
        if self.valid:
            self.angle = wrap(self.angle + .5 * dt * (self.rate + rate))
            self.F[:self.n, self.n:] = -dt * self.eye
            self.P = self.F @ self.P @ self.F.T
            self.P.flat[::2*self.n+1] += dt * self.noise
        self.rate = rate
        # Require the whole chain to be quiet: cancelling a shared rotation
        # in the hinge rates is not evidence of a valid gravity measurement.
        if np.max(np.linalg.norm(w, axis=1)) > radians(1.5) or np.max(abs(norm / self.norm - 1)) > .085:
            self.quiet = None
            self.count = 0
            self.status = 'gyro prediction' if self.valid else 'waiting for stationary gravity'
            return
        if self.quiet is None:
            self.quiet = stamp
            self.sum_accel = np.zeros((self.n, 3))
            self.sum_rates = np.zeros(self.n)
        self.count += 1
        self.sum_accel += accel / self.norm[:, None]
        self.sum_rates += measured
        if stamp - self.quiet < 400_000_000 or self.count < 6:
            return
        # Calibrate static offsets against the actual four measured zero vectors.
        up = np.einsum('ijk,ik->ij', self.geo.mounts, self.sum_accel / self.count)
        up += self.geo.up - self.zero_up
        up /= np.linalg.norm(up, axis=1)[:, None]
        rates = self.sum_rates / self.count
        self.sum_accel.fill(0.)
        self.sum_rates.fill(0.)
        self.count = 0
        if not self.valid:
            self._seed(up)
            if not self.valid:
                return
        predicted, J = self.gravity(self.angle)
        self.lever = np.linalg.norm(J.reshape(self.n, 3, self.n).diagonal(axis1=0, axis2=2), axis=0)
        weak = self.lever < MIN_LEVER
        J[:, weak] = 0.
        # ZARU directly observes differential bias. Prevent a weak hinge
        # from inheriting a gravity correction through cross-covariance.
        self._correct(rates - self.bias, self.zaru, radians(.15)**2)
        for i in np.flatnonzero(weak):
            for j in (i, i + self.n):
                variance = self.P[j, j]
                self.P[j, :] = self.P[:, j] = 0.
                self.P[j, j] = variance
        H = np.zeros((3*self.n, 2*self.n))
        H[:, :self.n] = J
        self._correct((up - predicted).ravel(), H, radians(2.)**2)
        self.rate = measured - self.bias
        self.status = 'gravity + zero rate' if not weak.any() else 'weak gravity: ' + ','.join(
            NAMES[i] for i in np.flatnonzero(weak))
