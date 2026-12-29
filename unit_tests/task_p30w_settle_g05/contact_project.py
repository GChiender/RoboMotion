"""Predict which approaching wheel will extend beyond the others in one control period."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
import pressure_grid as grid
from core_v01.controller import LIMBS
from core_v03.controller import DT
from measure import Contact, ROOT, sim, tl
from review import rows, check, BASE
from share_probe import jac, per_wheel
from stance_snapshot import extrapolate
from support_memory import Centered

MATRIX = tuple(
    ":".join(c)
    for c in product(
        ("motion", "reach"),
        ("max", "mean"),
        ("direct", "inverse"),
        ("FR", "front", "all"),
    )
)
CRITICAL = ("step", 0.9, -1.3, 150, 2, 1, 150)
METRICS = (
    "early_RL_n",
    "early_RL_20n",
    "early_RL_ns",
    "cycle_rl_n",
    "cycle_rl_20n",
    "early_all_20n",
)


def projection(now, forecast, basis):
    if basis not in ("max", "mean") or any(
        x.shape != (4,) or not np.isfinite(x).all() for x in (now, forecast)
    ):
        raise ValueError("four finite wheel extensions and max or mean required")
    aggregate = np.max if basis == "max" else np.mean
    level = np.array([aggregate(np.delete(forecast, i)) for i in range(4)])
    return np.where(forecast > now, np.maximum(forecast - level, 0.0), 0.0)


class Projected(Centered):
    config = MATRIX[0]

    def step(self, o, g, q, dq, command, mode="walk"):
        u = super().step(o, g, q, dq, command, mode)
        gain = 1.0 - self.share()
        if (
            self.recovery != "running"
            or not self.motion_ticks
            or command[2] >= 0
            or gain <= 0
        ):
            return u
        prediction, reference, servo, limbs = self.config.split(":")
        now, motion, _, reach, _ = extrapolate(o, g, q, dq, u)
        miss = projection(now, motion if prediction == "motion" else reach, reference)
        for i in {"FR": (1,), "front": (0, 1), "all": (0, 1, 2, 3)}[limbs]:
            if not miss[i]:
                continue
            p, d = u[8 + i, 3:5]
            ratio = 1.0 + d / (p * DT) if servo == "inverse" else 1.0
            dd = min(0.16, gain * ratio * miss[i] / max(0.1, jac(i, q, g)))
            u[8 + i, 0] -= dd
            u[4 + i, 0] += 0.5 * dd
        self._guard(u, q, dq)
        return u


def passes(row, prior):
    return (
        row["status"] == "ok"
        and all(float(row[f]) < float(prior[f]) for f in METRICS)
        and all(
            abs(float(row[f])) <= abs(float(prior[f])) for f in ("error", "peak_xy")
        )
    )


def one(job):
    name, case = job
    model = {"Contact": Contact, "Centered": Centered}.get(
        name, type("Projected", (Projected,), dict(config=name))
    )
    saved = {}

    class Recorded(sim.Recorder):
        def finish(self):
            d = super().finish()
            saved.update(d)
            return d

    with patch.object(sim, "Recorder", Recorded), patch.object(grid, "RawTurn", model):
        d = grid.one((None, "landing", case))
        if d["status"] == "ok":
            d.update(per_wheel(saved["normal"], case[3] + case[4]))
            d["early_all_20n"] = max(d["early_" + l + "_20n"] for l in LIMBS)
    return dict(config=name, **d)


def audit(path):
    records = rows(path)
    check(
        [r["config"] for r in records] == ["Contact", "Centered", *MATRIX], "coverage"
    )
    old = records[0]
    check(old["status"] == "ok" and records[1]["status"] == "ok", "controls")
    for r in records[1:]:
        if r["status"] == "ok":
            check(
                all(
                    r[n] == old[n]
                    for n in ("ref_sha", "cmd_sha", "accepted_sha", "gain_sha")
                ),
                "requests",
            )
            check(
                all(np.isfinite(float(r[n])) and float(r[n]) > 0 for n in METRICS),
                "forces",
            )
    picked = [r["config"] for r in records[2:] if passes(r, old)]
    return dict(
        examined=len(MATRIX),
        valid=sum(r["status"] == "ok" for r in records[2:]),
        qualified=picked,
    )


def run(path, n):
    with ProcessPoolExecutor(n) as pool:
        out = list(pool.map(one, product(["Contact", "Centered", *MATRIX], [CRITICAL])))
    tl.table(path, out)
    print(audit(path))
    for r in out:
        print(
            r["config"],
            r["status"],
            *[round(r[k], 3) for k in (*METRICS, "error", "peak_xy") if k in r],
        )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
