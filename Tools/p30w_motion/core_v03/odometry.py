"""Instantaneous no-slip estimate from joint feedback, body angular rate and gravity.
Simulation only. Actual contact, floor height, slip, base translation are not observed.
"""

import numpy as np
from core_v01.controller import FORE, SIDE, REF, WHEEL_RADIUS


def rolling(omega, down, q, dq):
    # Forward kinematics of the four cylindrical wheels in core_v01/plant.xml.
    a, t, k = np.asarray(q)[:12].reshape(3, 4)
    da, dt, dk, dw = np.asarray(dq).reshape(4, 4)
    c, s = np.cos(a - REF), np.sin(a - REF)
    x = -0.32 * (np.sin(t) + np.sin(t + k)) + FORE * 0.3015
    z = -0.32 * (np.cos(t) + np.cos(t + k))
    y = SIDE * 0.21279
    ry = y * c - z * s
    rz = y * s + z * c
    dx = -0.32 * (np.cos(t) * dt + np.cos(t + k) * (dt + dk))
    dz = 0.32 * (np.sin(t) * dt + np.sin(t + k) * (dt + dk))
    # Lowest point on the ideal rim of each finite cylinder.
    gx, gy, gz = down
    dot = c * gy + s * gz
    mul = WHEEL_RADIUS / np.sqrt(gx * gx + (gy - dot * c) ** 2 + (gz - dot * s) ** 2)
    ex = mul * gx
    ey = mul * (gy - dot * c) + np.sign(dot) * 0.0225 * c
    ez = mul * (gz - dot * s) + np.sign(dot) * 0.0225 * s
    height = (x + ex) * gx + (ry + SIDE * 0.067 + ey) * gy + (rz + ez) * gz
    wx, wy, wz = omega
    roll = dt + dk + dw
    # COM translation that would make each contacting rim stationary.
    vx = (
        -dx
        - wy * rz
        + wz * (ry + SIDE * 0.067)
        - (wy + roll * c) * ez
        + (wz + roll * s) * ey
    )
    vy = dz * s + rz * da - wz * x + wx * rz - (wz + roll * s) * ex + (wx + da) * ez
    support = height >= height.max() - 1e-12
    return np.array([vx[support].mean(), np.median(vy)])


def sweep(angle):
    # Unit slope while planted. Return smoothly through swing.
    phase = (angle + np.array([0.0, 0.5, 0.5, 0.0]) + 0.08) % 1.0
    r = np.clip((phase - 0.55) / 0.45, 0.0, 1.0)
    return np.where(phase < 0.55, 0.275 - phase, 0.55 * (r * r * (3.0 - 2.0 * r) - 0.5))
