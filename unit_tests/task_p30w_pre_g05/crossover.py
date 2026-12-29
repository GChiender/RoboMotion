"""E2 phase / wheel / leg crossover. Isolated, recorded MuJoCo trajectories only."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import permutations, product
from pathlib import Path
import csv
import sys

import numpy as np
import timeline as tl
import restart_map as r

KEYS = ("initial", "legs", "wheels")
CELLS = tuple(product((0, 1), repeat=3))


def effects(values):
    tl.need(
        set(values) == set(CELLS) and np.isfinite(list(values.values())).all(),
        "incomplete crossover",
    )
    terms = np.zeros((6, 3))
    for i, order in enumerate(permutations(range(3))):
        where = [0, 0, 0]
        for j in order:
            before = values[tuple(where)]
            where[j] = 1
            terms[i, j] = values[tuple(where)] - before
    np.testing.assert_allclose(
        terms.sum(axis=1), values[1, 1, 1] - values[0, 0, 0], atol=1e-10, rtol=0
    )
    return terms.mean(axis=0), np.stack([terms.min(axis=0), terms.max(axis=0)], axis=1)


def splice(legs, wheels):
    tl.need(legs.shape == wheels.shape and legs.shape[1:] == (16, 6), "actuator shape")
    out = legs.copy()
    out[:, 12:] = wheels[:, 12:]
    return out


class FrozenTail:
    def __init__(self, packet):
        self._next = iter(packet)

    def step(self, omega, gravity, q, dq, command, mode):
        tl.need(
            mode == "stand" and not any(command) and gravity[2] <= -0.65,
            "unexpected phase",
        )
        return next(self._next)


def roll(src, packet=None):
    w = deepcopy(src)
    if packet is not None:
        w.controller = FrozenTail(packet)
    mit = []
    phys = []
    y = []
    for _ in range(75):
        y.append(r.yaw(w.data))
        mit.append(w.step(r.ZERO, "stand"))
        phys.append(np.r_[w.data.qpos, w.data.qvel])
    speed, rate = [np.linalg.norm(u) for u in np.split(w.data.qvel[:6], 2)]
    mit = np.stack(mit)
    dy = np.degrees(np.unwrap(y) - y[0])
    cap = int((abs(mit[:, 12:, 1]) >= 15).sum())
    clips = int(w.saturation.sum() - src.saturation.sum())
    return (
        dict(
            tail_deg=np.median(dy[-25:]),
            after_600_deg=dy[30],
            clips=clips,
            limits=cap,
            peak_rate=max(abs(np.stack(phys)[:, len(w.data.qpos) + 5])),
            speed=speed,
            rate=rate,
            stop_ok=int(speed < 0.03 and rate < 0.06),
        ),
        mit,
        np.stack(phys),
    )


def compare(job):
    w, sign, n = job
    h = dict(w=w, sign=sign, n=n)
    world = r.warm(r.settling.Controller)
    for amp in [w] * n + [0.0] * 74:
        world.step((0.0, 0.0, amp))
    states = []
    base = []
    for key in ("keep", "forget"):
        state = r.fork(world, key)
        for _ in range(150):
            state.step((0.0, 0.0, w * sign))
        tl.need(not state.saturation.any(), "prior clipping")
        states.append(state)
        base.append(roll(state))
    rows = []
    vals = {}
    for x, y, z in CELLS:
        packet = splice(base[y][1], base[z][1])
        result, u, phys = roll(states[x], packet)
        np.testing.assert_array_equal(packet, u)
        matched = x == y == z
        if matched:
            np.testing.assert_array_equal(phys, base[x][2])
            tl.need(result == base[x][0], "MIT replay mismatch")
        rows.append(
            dict(**h, initial=x, legs=y, wheels=z, matched=int(matched), **result)
        )
        vals[x, y, z] = result["tail_deg"]
    means, bounds = effects(vals)
    bad = sum(
        int(row["clips"] + row["limits"] > 0 or not row["stop_ok"]) for row in rows
    )
    delta = dict(**h, total_tail_deg=vals[1, 1, 1] - vals[0, 0, 0], bad_cells=bad)
    for i, k in enumerate(KEYS):
        index = tuple(int(a == i) for a in range(3))
        delta[k + "_only"] = vals[index] - vals[0, 0, 0]
        delta[k + "_order_mean"] = means[i]
        delta[k + "_min"] = bounds[i, 0]
        delta[k + "_max"] = bounds[i, 1]
    return rows, delta


def run(out, workers):
    with (out.parent / "同状态重启.csv").open(encoding="utf-8-sig") as f:
        ref = {
            (float(r["w"]), int(r["sign"]), int(r["n"]), r["branch"]): float(
                r["tail_deg"]
            )
            for r in csv.DictReader(f)
        }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = list(pool.map(compare, product((-1.3, 1.3), (-1, 1), range(151, 174))))
    rows = [z for block, _ in data for z in block]
    for z in rows:
        if z["matched"]:
            branch = "forget74" if z["initial"] else "keep74"
            tl.need(
                abs(ref[z["w"], z["sign"], z["n"], branch] - z["tail_deg"]) < 1e-10,
                "old tail mismatch",
            )
    changes = [d for _, d in data]
    clean = [d for d in changes if not d["bad_cells"]]
    report = {}
    for key, subset in (("all", changes), ("complete_groups", clean)):
        report[key] = dict(n=len(subset))
        if subset:
            for field in (
                "total_tail_deg",
                *(k + s for k in KEYS for s in ("_only", "_order_mean")),
            ):
                report[key][field] = r.describe([d[field] for d in subset])
            for k in KEYS:
                report[key][k + "_order_dependent_sign"] = sum(
                    d[k + "_min"] < 0 < d[k + "_max"] for d in subset
                )
    report.update(
        rows=len(rows),
        matched=sum(z["matched"] for z in rows),
        clipped=sum(z["clips"] > 0 for z in rows),
        clips=sum(z["clips"] for z in rows),
        limits=sum(z["limits"] for z in rows),
        bad_stop=sum(1 - z["stop_ok"] for z in rows),
    )
    tl.table(out / "交叉结果.csv", rows)
    tl.table(out / "交叉差分.csv", changes)
    tl.dump(out / "cross.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
