"""Causal estimate of a single observable rolling component on the fitted plane."""
import mujoco as mj
import numpy as np


def estimate(values, gaps, mode):
    """Solve a weighted scalar Huber problem, with a zero-centred shrinkage control."""
    v, gap = np.asarray(values), np.asarray(gaps)
    if v.shape != (4,) or gap.shape != (4,) or not np.isfinite([v, gap]).all():
        raise ValueError("four finite contact observations required")
    if mode not in ("mean", "gap", "robust", "shrink", "reverse"):
        raise ValueError(mode)
    weights = np.exp((gap.min()-gap)/.008)
    if mode in ("mean", "gap"):
        speed = v.mean() if mode == "mean" else np.average(v, weights=weights)
    else:
        # Bisection also handles the interval of solutions of an even split.
        lo, hi = v.min(), v.max()
        for _ in range(48):
            speed = (lo+hi)*.5
            score = weights @ np.clip(v-speed, -.04, .04)
            if score == 0:
                break
            if score > 0:
                lo = speed
            else:
                hi = speed
    return float(np.clip(speed, -.2, .2)) * {"shrink": .5, "reverse": -.5}.get(mode, 1.)


def constraints(model, data, wheel_ids):
    """Return body forward, individual longitudinal constraints and lowest rim heights."""
    if sorted(wheel_ids.values()) != list(range(4)):
        raise ValueError("wheel order")
    frame = np.empty(9)
    mj.mju_quat2Mat(frame, data.qpos[3:7])
    forward = frame[[0, 3]]
    if np.linalg.norm(forward) < .5:
        raise ValueError("forward undefined")
    forward /= np.linalg.norm(forward)
    v = np.empty(4)
    gap = np.empty(4)
    jac = np.empty((3, model.nv))
    for geom, index in wheel_ids.items():
        if model.geom_type[geom] != mj.mjtGeom.mjGEOM_CYLINDER:
            raise ValueError("cylindrical wheel required")
        axle = data.geom_xmat[geom].reshape(3, 3)[:, 2]
        tangent = np.array([axle[1], -axle[0]])
        alignment = tangent @ forward
        if abs(alignment) < .5:
            raise ValueError("ill-conditioned longitudinal projection")
        radial = np.array([0., 0., 1.])-axle[2]*axle
        radius, width = model.geom_size[geom, :2]
        point = data.geom_xpos[geom] - radius * radial/np.linalg.norm(radial)
        gap[index] = point[2] - width*abs(axle[2])
        mj.mj_jac(model, data, jac, None, point, model.geom_bodyid[geom])
        velocity = jac[:2] @ data.qvel - data.qvel[:2]
        v[index] = -(velocity @ tangent)/alignment
    return forward, v, gap
