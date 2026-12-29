"""Offline test of a no-slip hypothesis using only delayed proprioception."""

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from core_v01.controller import REF, FORE, SIDE, WHEEL_RADIUS
from core_v01.__main__ import simulate, experiment
from core_v03.controller import Controller
from dev import HERE, write, freeze
import shutil


def contacts(obs):
    gyro, g = obs[:, :3], obs[:, 3:6]
    a, t, k, _ = np.split(obs[:, 6:22], 4, axis=1)
    da, dt, dk, dw = np.split(obs[:, 22:], 4, axis=1)
    c, s = np.cos(a - REF), np.sin(a - REF)
    x = -0.32 * (np.sin(t) + np.sin(t + k))
    z = -0.32 * (np.cos(t) + np.cos(t + k))
    y = SIDE * 0.21279
    ry = y * c - z * s
    rz = y * s + z * c
    p = np.stack((FORE * 0.3015 + x, SIDE * 0.067 + ry, rz), axis=-1)
    axis = np.stack((np.zeros_like(a), c, s), axis=-1)
    dx = -0.32 * (np.cos(t) * dt + np.cos(t + k) * (dt + dk))
    dz = 0.32 * (np.sin(t) * dt + np.sin(t + k) * (dt + dk))
    v = np.stack((dx, -dz * s - rz * da, dz * c + ry * da), axis=-1)
    normal = (axis * g[:, None, :]).sum(2, keepdims=True)
    roll = g[:, None, :] - normal * axis
    off = (
        WHEEL_RADIUS * roll / np.linalg.norm(roll, axis=-1, keepdims=True)
        + np.sign(normal) * 0.0225 * axis
    )
    w = gyro[:, None, :] + axis * (dt + dk + dw)[:, :, None]
    w[:, :, 0] += da
    est = -v - np.cross(gyro[:, None, :], p) - np.cross(w, off)
    h = ((p + off) * g[:, None, :]).sum(2)
    return est, h


def example(cmd):
    v = simulate(*experiment("custom", cmd, 5.0), controller=Controller())
    k = slice(165, 315)
    e, h = contacts(v["observation"][k])
    a, b, c, d = v["base"][k, 3:].T
    x, y, z = v["velocity"][k, :3].T
    realxy = np.column_stack(
        (
            (1 - 2 * (c * c + d * d)) * x
            + 2 * (b * c + a * d) * y
            + 2 * (b * d - a * c) * z,
            2 * (b * c - a * d) * x
            + (1 - 2 * (b * b + d * d)) * y
            + 2 * (c * d + a * b) * z,
        )
    )
    j = np.argsort(h, axis=1)[:, -2:]
    top = e[np.arange(len(j))[:, None], j].mean(1)
    items = dict(
        four=e.mean(1),
        deepest=e[np.arange(len(j)), j[:, -1]],
        two=top,
        median=np.median(e, axis=1),
    )
    return dict(
        command=cmd,
        actual=realxy.mean(0).tolist(),
        methods={
            key: dict(
                pred=y[:, :2].mean(0).tolist(),
                err=np.sqrt(((realxy - y[:, :2]) ** 2).mean(0)).tolist(),
            )
            for key, y in items.items()
        },
    )


if __name__ == "__main__":
    folder = HERE / "development" / "odometry01"
    frozen = freeze(folder, [])
    shutil.copyfile(__file__, folder / "rolling.py")
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(
            pool.map(
                example,
                [
                    (0.0, 0.0, s * a)
                    for a in (
                        0.1,
                        0.15,
                        0.18,
                        0.25,
                        0.27,
                        0.36,
                        0.45,
                        0.6,
                        0.72,
                        0.9,
                        1.1,
                        1.3,
                    )
                    for s in (1, -1)
                ],
            )
        )
    write(folder / "pred.json", rows)
    actual = np.array([r["actual"] for r in rows])
    print("zero", np.sqrt((actual**2).mean(0)))
    for method in rows[0]["methods"]:
        est = np.array([r["methods"][method]["pred"] for r in rows])
        print(
            method,
            np.sqrt(((actual - est) ** 2).mean(0)),
            (np.sign(est) == np.sign(actual)).sum(0),
            np.diag(np.corrcoef(est.T, actual.T), 2),
        )
    print(np.round(np.c_[actual, est], 3))
