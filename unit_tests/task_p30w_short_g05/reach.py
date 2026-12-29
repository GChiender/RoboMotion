"""Ablation of vertical velocity projection at a restart. No world input."""

import numpy as np
from core_v01.controller import SIDE, REF, DT


def soften(u, q, dq, age, f):
    if age > 1:
        return
    h = q[:4] - REF
    t = q[4:8]
    b = t + q[8:12]
    length = 0.32 * (np.cos(t) + np.cos(b))
    j = np.array(
        [
            -length * np.sin(h) - SIDE * 0.21279 * np.cos(h),
            -0.32 * np.cos(h) * (np.sin(t) + np.sin(b)),
            -0.32 * np.cos(h) * np.sin(b),
        ]
    )
    pos = u[:12, 0].reshape(3, 4)
    v = dq[:12].reshape(3, 4) * DT
    delta = pos - q[:12].reshape(3, 4) - 0.002 * dq[:12].reshape(3, 4)
    if "commanded" in f:
        v = delta
    elif "predicted" in f:
        v = (v + delta) / 2
    ell = length * np.cos(h) - SIDE * 0.21279 * np.sin(h)
    amount = np.maximum(0.0, (j * v).sum(axis=0))
    if "air" in f:
        amount *= np.clip((0.64 * np.cos(0.79) - ell) / 0.038, 0.0, 1.0)
    if "pitchonly" in f:
        j[0] = 0.0
    if "weighted" in f:
        direction = j / u[:12, 3].reshape(3, 4)
    else:
        direction = j
    scale = 1.0 if "full" in f else 0.5
    pos -= scale * amount * direction / np.maximum(1e-9, (j * direction).sum(axis=0))
