"""Only first-event timing on measured fixed input. No plant or actuation."""
import numpy as np
from s2r_drift.latch import Track


def literal(t, active, zero, v):
    obj = Track()
    for tick, yes, hold, acc in zip(t.tolist(), active.tolist(), zero.tolist(), v.tolist(), strict=True):
        reason = obj.step(int(tick), bool(yes), acc, bool(hold))
        if reason:
            return int(tick), reason
    return None, None


def replay(t, active, zero, v):
    """Array equivalent on finite, perfectly timed archived records only."""
    if not (len(t) == len(active) == len(zero) == len(v) and t[0] <= -1000 and 0 in t
            and np.all(np.diff(t) == 20) and np.isfinite(v).all() and v.shape[1:] == (2,)):
        raise ValueError("invalid sealed input")
    idle = (t >= -1000) & (t < 0) & zero
    if idle.sum() != 50 or active[idle].sum() < 20:
        return 0, 'imu_unready'
    offset = v[idle].mean(axis=0)
    length = np.linalg.norm(offset)
    if abs(length - .1) < 1.e-10:
        return literal(t, active, zero, v)
    if length > .1:
        return 0, 'imu_unready'
    i = np.arange(len(t))
    start = np.maximum.accumulate(np.where((t >= 0) & active, i, -1))
    stop = np.maximum.accumulate(np.where(~zero, i, -1))
    reset = np.maximum.accumulate(np.where(start <= stop, i, -1))
    ready = (i - reset >= 20)[19:]
    integral = np.vstack(([0., 0.], np.cumsum(v - offset, axis=0)))
    speed = np.linalg.norm(integral[20:] - integral[:-20], axis=1) * .02
    if np.any(ready & (abs(speed - .02) < 1.e-10)):
        return literal(t, active, zero, v)
    hits = np.flatnonzero(ready & (speed > .020))
    return (int(t[hits[0]+19]), 'inertial_motion') if hits.size else (None, None)


def tilt(world, axis, degrees):
    rad = np.deg2rad(degrees)
    xy = world[:, :2].copy()
    xy[:, axis] = world[:, axis] * np.cos(rad) + world[:, 2] * np.sin(rad)
    return xy


def classify(event, onset, crossing):
    ms, reason = event
    if reason == 'imu_unready':
        return 'refused'
    if onset is None:
        return 'quiet' if ms is None else 'false'
    if ms is None:
        return 'miss'
    if ms <= onset:
        return 'premature'
    if crossing is not None and ms >= crossing:
        return 'late'
    return 'hit'


def first80(plant, onset):
    # Plant row 0 corresponds to +20 ms. The slope changes after the onset observation.
    xy = plant[onset//20-1:, :2]
    exceed = np.flatnonzero(np.linalg.norm(xy - xy[0], axis=1) > .08)
    return onset + int(exceed[0])*20 if exceed.size else None
