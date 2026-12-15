"""Offline timing and threshold accounting. Distances are mm and angles are degrees."""
import numpy as np


def margin(position, pos_pad, angle, pad, relative):
    values = np.array([position, pos_pad, angle, pad])
    if not np.isfinite(values).all() or np.min(values) < 0:
        raise ValueError('margin')
    limit = 50 if relative else 80
    p = position + pos_pad
    q = angle + pad
    failure = [key for key, failed in [('distance', p > limit), ('angle', q > 5)] if failed]
    return dict(mm=position, pos_pad_mm=pos_pad, bound_mm=p, limit_mm=limit,
                slack_mm=limit-p, deg=angle, pad_deg=pad, bound_deg=q, limit_deg=5,
                slack_deg=5-q, failed='+'.join(failure) or 'none')


def zero_windows(command, steps, step):
    if (command.shape != (len(steps), 3) or not np.isfinite(command).all()
            or not np.array_equal(steps, steps.astype(int))):
        raise ValueError('motion sequence')
    zero = abs(command).max(axis=1) <= 1.e-10
    edges = np.flatnonzero(np.diff(np.r_[False, zero, False])).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in edges if a and steps[a] == step-1]


def estimate(obs, gyro, k):
    if k < 26 or not (k < len(obs) == len(gyro)):
        raise ValueError('sample count')
    o = obs[k-26:k+1]
    g = gyro[k-25:k+1]
    if (not np.array_equal(g[:, 0], o[1:, 0]) or not np.array_equal(g[:, 1], g[:, 0]-5)
            or not np.all(np.diff(o[:, 0]) == 20) or not np.isfinite(o).all()
            or not np.isfinite(g).all()):
        raise ValueError('time axis')
    v = np.diff(o[:, 2:4], axis=0)*50
    extrapolated = 1.5*v[1:]-.5*v[:-1]
    magnitude = np.linalg.norm(v[1:], axis=1)
    bound = float(max(magnitude.max(), np.linalg.norm(extrapolated, axis=1).max()) + np.sqrt(2)*.0001)
    spin = float(np.max(np.abs(o[-25:, 5])) + .000005)
    xyz = float(np.linalg.norm(g[:, 2:5], axis=1).max())
    return dict(current_mm_s=magnitude[-1]*1000, observed_mm_s=bound*1000,
                observed_wz=spin, observed_xyz=xyz, speed_ok=int(bound <= .01 and spin <= .05 and xyz <= .05))


def prefix(x, y):
    n = min(len(x), len(y))
    if x.shape[1:] != y.shape[1:] or n == 0:
        raise ValueError('inconsistent traces')
    hits = np.flatnonzero((x[:n] != y[:n]).reshape(n, -1).any(axis=1))
    return int(hits[0]) if hits.size else n


def pause(rows):
    if not rows or any(b['t_ms'] - a['t_ms'] != 20 for a, b in zip(rows, rows[1:])):
        raise ValueError('alignment')
    local = [r for r in rows if r['from_zero_ms'] >= 0]
    observed = next((r for r in local if r['speed_ok']), None)
    physical = next((r for r in local if r['physical_peak_mm_s'] <= 10 and r['physical_peak_spin'] <= .05), None)
    logged = next((r for r in local if r['visible_stop']), None)
    return dict(first_est_ms=observed['t_ms'] if observed else None,
                first_physics_ms=physical['t_ms'] if physical else None,
                first_stop_ms=logged['t_ms'] if logged else None,
                peak_mm_s_at_est=observed['physical_peak_mm_s'] if observed else None,
                peak_spin_at_est=observed['physical_peak_spin'] if observed else None)
