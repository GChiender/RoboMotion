"""Causal detector for four simultaneous wheel braking commands, on a board clock."""
import numpy as np

MS = 1_000_000
STEP = MS // 2
WAIT = 100 * MS


def asof(stamps, t, reserve=0):
    if stamps.ndim != 1 or stamps.dtype.kind != 'i' or np.any(np.diff(stamps) <= 0):
        raise ValueError('gyro clock')
    if not 0 <= reserve <= 10*MS:
        raise ValueError('invalid reserve')
    index = stamps.searchsorted(t-reserve, 'right') - 1
    if index < 0 or not 0 <= t-stamps[index] <= 10*MS:
        raise ValueError('stale IMU')
    return index


def apply(qvel, omega):
    if qvel.shape != (22,) or np.shape(omega) != (3,) or not np.all(np.isfinite(omega)):
        raise ValueError('state')
    old = qvel[3:6].copy()
    qvel[3:6] = omega
    return old


class Brake:
    def __init__(self, max_gap):
        self.max_gap = max_gap
        self.last = None
        self.moving = False
        self.pending = None
        self.count = 0

    def push(self, stamp, wheels):
        if (self.last is not None and not 0 < stamp-self.last <= self.max_gap
                or wheels.shape[0] != 4 or not np.isfinite(wheels[:, [1, 4]]).all()):
            raise ValueError('wheel packet')
        if self.moving and (wheels[:, 4] == 5).all() and not wheels[:, 1].any():
            if self.pending is not None:
                raise ValueError('overlapping switches')
            self.count += 1
            self.pending = (self.count, stamp, stamp + WAIT)
        self.moving = bool((wheels[:, 4] == 3).all())
        self.last = stamp

    def poll(self, now):
        p = self.pending
        if p is None or now < p[2]:
            return None
        if now - p[2] >= STEP:
            raise ValueError('missed physical step')
        self.pending = None
        return p


def restrict(stamps, gyro, cuts):
    indices = np.array([asof(stamps, when) for when in cuts])
    stop = indices[-1]+1
    result = np.full((stop, 3), np.nan)
    result[indices] = gyro[indices]
    return stamps[:stop], result
