"""Causal pre-step state conditioning and exact four-factor attribution."""
from math import comb

import numpy as np

FACTORS = ('gyro', 'leg_dq', 'wheel_dq', 'mit')


def latest(clock, at, limit):
    if clock.ndim != 1 or np.any(np.diff(clock) <= 0):
        raise ValueError('clock')
    j = clock.searchsorted(at, 'right') - 1
    if j < 0 or not 0 <= at-clock[j] <= limit:
        raise ValueError('stale or unavailable')
    return j


def seed(v, vi, gyro, dq, mask):
    if (v.shape != (22,) or gyro.shape != (3,) or dq.shape != (16,)
            or not np.array_equal(np.sort(vi), np.arange(6, 22))
            or not np.all(np.isfinite(np.r_[v, gyro, dq])) or mask not in range(16)):
        raise ValueError('incomplete state')
    out = v.copy()
    if mask & 1:
        out[3:6] = gyro
    if mask & 2:
        out[vi[:12]] = dq[:12]
    if mask & 4:
        out[vi[12:]] = dq[12:]
    return out


def effects(values):
    x = np.asarray(values, dtype=float)
    if x.shape != (16,) or not np.isfinite(x).all():
        raise ValueError('incomplete factorial')
    result = np.array([sum((x[m | bit] - x[m]) / (4 * comb(3, m.bit_count()))
                           for m in range(16) if not m & bit) for bit in (1, 2, 4, 8)])
    np.testing.assert_allclose(result.sum(), x[15]-x[0], atol=1e-10, rtol=0)
    return result


def full_angle(sim_first, sim_post, true_first, true_total, true_post):
    if (not np.isfinite([sim_first, sim_post, true_first, true_total, true_post]).all()
            or abs(true_first + true_post - true_total) > 1e-10):
        raise ValueError("inconsistent split")
    return sim_first + sim_post


def hold(wz):
    """Naive body-z rate continuation over 300 ms in degrees."""
    return np.degrees(wz * 0.300)
