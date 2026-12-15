"""Offline three-joint vertical support diagnostic. No measured forces are assumed."""
import numpy as np


def vertical(matrices, rhs):
    """Convert grouped hip/thigh/calf generalized efforts into per-leg Fz."""
    if (matrices.shape != (4, 3, 3) or rhs.shape != (12,)
            or not np.isfinite(rhs).all() or not np.isfinite(matrices).all()
            or np.max(np.linalg.cond(matrices)) > 100):
        raise ValueError('leg Jacobian or effort')
    return np.linalg.solve(matrices, rhs.reshape(3, 4).T[..., None])[:, 2, 0]


def shares(load):
    """Four percentages. Keep signed estimates to expose negative proxies."""
    if (load.ndim != 2 or load.shape[1] != 4 or not np.isfinite(load).all()
            or np.any(load.sum(axis=1) <= 0)):
        raise ValueError('no identifiable support')
    return 100 * load / load.sum(axis=1, keepdims=True)


def acceleration(times, vel, half=5):
    """Centered derivative at ~500 Hz, excludes boundaries."""
    if (len(times) != len(vel) or half < 1 or len(times) <= 2 * half
            or np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > 4000000
            or not np.isfinite(vel).all()):
        raise ValueError('missing support')
    width = 2 * half
    return (vel[width:] - vel[:-width]) / ((times[width:] - times[:-width])[:, None] * 1e-9)


def align(t, start_ns, length):
    """Latest simulated state no later than feedback, half-ms simulation clock."""
    i = (t - start_ns) // 500000
    if np.any(i < 0) or np.any(i >= length) or np.any(np.diff(i) <= 0):
        raise ValueError('no unique simulated state')
    return i
