"""Measure residual late yaw of development motions relative to their release time."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
from full_imu import motion, evaluate
from review import BASE, rows
from measure import tl
from core_v03.controller import FORE, Q_STAND
from driver_witness import rates, trace, CONDITIONS

LIMIT = (1, 0.9, 1.3, 163, 20, 22)


def stats(d, p):
    i = p.off
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0])) - np.degrees(p.first + p.second)
    true = rates(d)
    result = []
    pos = FORE @ (d["mit"][i - 1, :4, 0] - Q_STAND[:4]) / 4
    for j in range(i - 10, i + 200):
        t = j * 40
        q = d["mit"][j, :4, 0]
        result.append(
            dict(
                tick=j - i,
                ms=20 * (j - i),
                error=y[j],
                target=d["request"][j],
                accept=d["accepted"][j],
                wx=d["gyro"][j, 0],
                wy=d["gyro"][j, 1],
                wz=d["gyro"][j, 2],
                psi_rate=true[t - 1],
                hip=float(FORE @ (q - Q_STAND[:4]) / 4),
                brake=pos,
                **{
                    name: np.mean(d["normal"][t : t + 40, l])
                    for l, name in enumerate(["fl", "fr", "rl", "rr"])
                },
            )
        )
    return result


def one(item):
    k, label, folder = item
    d, p, z = trace(k, label)
    detail = stats(d, p)
    v = evaluate(k, d, p, z)
    with (folder / (label + ".npz")).open("xb") as f:
        np.savez_compressed(f, **d)
    return dict(label=label, **v), [dict(label=label, **r) for r in detail]


def basic(path):
    path.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        a = list(pool.map(one, product([LIMIT], CONDITIONS, [path])))
    tl.table(path / "rollouts.csv", [x[0] for x in a])
    tl.table(path / "tail.csv", [z for x in a for z in x[1]])


if __name__ == "__main__":
    basic(BASE / "brake-tail")
