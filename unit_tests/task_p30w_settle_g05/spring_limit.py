"""Static force equivalent in the knee-extension direction on predicted touchdown."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
import sys
import numpy as np
from contact_project import (
    Centered,
    CRITICAL,
    ROOT,
    BASE,
    check,
    rows,
    projection,
    passes,
    grid,
    sim,
    tl,
    jac,
    extrapolate,
    per_wheel,
    LIMBS,
    Contact,
)

OPTIONS = tuple(
    ":".join(opt)
    for opt in product(
        ("2", "3"),
        ("calf", "pair"),
        ("front", "diagonal", "all"),
        ("moving", "target", "always"),
    )
)
WEIGHT = 57.2697625 * 9.81


def retreat(u, q, J, load, method):
    check(
        method in ("calf", "pair")
        and np.isfinite([*u.flat, *q, J, load]).all()
        and J > 0
        and load > 0,
        "invalid compliance",
    )
    pos, v, ff, k, d, _ = u.T
    check(k.min() > 0, "invalid stiffness")
    axis = np.array([-0.5, 1.0])
    excess = axis @ (ff + k * (pos - q) + d * v) - max(J, 0.1) * load
    span = axis if method == "pair" else np.array([0.0, 1.0])
    return -span * np.clip(excess / (axis @ (k * span)), 0.0, 0.16)


def select_wheel(now, motion, target, kind):
    if kind == "moving":
        return (motion > now) & (motion >= motion.max())
    if kind == "target":
        return target >= now.max()
    if kind == "always":
        return np.ones(4, bool)
    raise ValueError(kind)


class SpringLimit(Centered):
    option = OPTIONS[0]

    def step(self, o, g, q, dq, cmd, mode="walk"):
        u = super().step(o, g, q, dq, cmd, mode)
        gain = 1.0 - self.share()
        if (
            self.recovery != "running"
            or not self.motion_ticks
            or cmd[2] >= 0
            or gain <= 0
        ):
            return u
        n, mode, group, start = self.option.split(":")
        now, motion, target, _, _ = extrapolate(o, g, q, dq, u)
        active = select_wheel(now, motion, target, start)
        for i in {"front": (0, 1), "diagonal": (1, 2), "all": range(4)}[group]:
            if not active[i]:
                continue
            ix = [4 + i, 8 + i]
            u[ix, 0] += gain * retreat(
                u[ix], q[ix] + 0.002 * dq[ix], jac(i, q, g), WEIGHT / int(n), mode
            )
        self._guard(u, q, dq)
        return u


def one(job):
    option, k = job
    model = {"Contact": Contact, "Centered": Centered}.get(
        option, type("Landing", (SpringLimit,), dict(option=option))
    )
    cache = {}

    class Record(sim.Recorder):
        def finish(self):
            d = super().finish()
            cache.update(d)
            return d

    with patch.object(sim, "Recorder", Record), patch.object(grid, "RawTurn", model):
        r = grid.one((None, "contact", k))
    if r["status"] == "ok":
        j = k[3] + k[4]
        normal = cache["normal"]
        r.update(per_wheel(normal, j))
        r.update(
            {
                "later_" + m.removeprefix("early_"): v
                for m, v in per_wheel(normal, j + 24).items()
                if m.startswith("early_")
            }
        )
        for name in ("early", "later", "whole"):
            r[name + "_all_20n"] = max(r[name + "_" + l + "_20n"] for l in LIMBS)
    return dict(option=option, **r)


def audit(path):
    d = rows(path)
    check([r["option"] for r in d] == ["Contact", "Centered", *OPTIONS], "option grid")
    before = d[0]
    keep = []
    for r in d[2:]:
        if r["status"] == "ok":
            check(
                all(
                    r[f] == before[f]
                    for f in ["cmd_sha", "ref_sha", "accepted_sha", "gain_sha"]
                ),
                "input",
            )
            if passes(r, before) and all(
                float(r[x]) <= float(before[x])
                for x in ("later_all_20n", "whole_all_20n")
            ):
                keep.append(r["option"])
    return dict(
        attempts=len(OPTIONS),
        completed=sum(r["status"] == "ok" for r in d[2:]),
        early=sum(passes(r, before) for r in d[2:]),
        both=keep,
    )


def run(path, n):
    with ProcessPoolExecutor(n) as pool:
        out = list(
            pool.map(one, product(["Contact", "Centered", *OPTIONS], [CRITICAL]))
        )
    tl.table(path, out)
    print(audit(path))
    for r in out:
        print(
            r["option"],
            r["status"],
            *[
                round(r[k], 3)
                for k in (
                    "early_RL_n",
                    "early_RL_20n",
                    "early_RL_ns",
                    "early_all_20n",
                    "later_all_20n",
                    "whole_all_20n",
                    "error",
                    "peak_xy",
                )
                if k in r
            ],
        )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
