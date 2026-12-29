"""Single turns from rest. Do not advance the release on a sub-command hip estimate."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from math import isfinite
import sys
import independent
from core_v03.controller import DT, LOW
from angle_control import Approach
from fine_heading import (
    Braked,
    sim,
    measure,
    TestStand,
    score,
    INPUTS,
    BASE,
    delayed,
    check,
    tl,
    rows,
    compare,
)
from from_stand import sweep, CONDITIONS


def pending(sign, remaining, rate, h):
    if h is None or sign not in (-1, 1) or not all(map(isfinite, (remaining, rate, h))):
        return False
    v = sign * rate
    return bool(
        LOW <= v <= Approach.ceiling
        and sign * remaining > 1.5 * DT * v
        and 0 < sign * h < DT * LOW
    )


class Small(TestStand):
    held = False

    def next(self, tick, omega, down, cancel=False):
        live = self.status == "running"
        cmd = super().next(tick, omega, down, cancel)
        if not live or self.status not in ("released", "running"):
            return cmd
        if self.held:
            if cmd:
                self.ticks -= 1
                self.status = "released"
            return 0.0
        if (
            self.status == "released"
            and self.ticks > 0
            and self.ticks + 1 < self.timeout
            and pending(
                self.sign,
                self.target - self.angle,
                self.last,
                self.controller.hip_forecast,
            )
        ):
            self.held = True
            self.ticks += 1
            self.status = "running"
            self.previous = self.terminal
            return self.sign * self.terminal
        return cmd


def run_one(k):
    label, mu, target = k
    plans = []

    def new(target, controller):
        p = Small(target, controller)
        plans.append(p)
        return p

    with (
        patch.object(independent, "World", delayed(independent.World, label)),
        independent.setup({}, None, 500),
    ):
        w = sim.warm(mu, [], Braked)
        r, d = measure(w, target, 500, cls=new)
    return dict(
        label=label, mu=mu, target=target, held=int(plans[0].held), **r, **score(r)
    )


def grid(stage):
    if stage == "60":
        return INPUTS
    if stage == "others":
        return tuple(
            (label, mu, t) for label in CONDITIONS for mu, t in sweep() if abs(t) != 60
        )
    raise ValueError(stage)


def audit(stage, a):
    key = lambda r: (r["label"], float(r["mu"]), int(r["target"]))
    base = {
        key(r): r
        for label in CONDITIONS
        for r in rows(BASE / "stand200" / (label + ".csv"))
        if r["pair"] == "0"
    }
    check(
        len(a) == len(grid(stage)) and set(map(key, a)) == set(grid(stage)),
        "angle coverage",
    )
    result = []
    for r in a:
        old = base[key(r)]
        held = int(r["held"])
        if held:
            check(
                held == 1
                and abs(float(r["active_s"]) - float(old["active_s"]) - DT) < 1e-10,
                "wrong tick count",
            )
        else:
            compare(r, old)
        result.append(
            dict(
                label=r["label"],
                mu=r["mu"],
                target=r["target"],
                held=held,
                **{"orig_" + f: x for f, x in score(old).items()},
                **score(r),
                **{
                    prefix + f: ref[f]
                    for prefix, ref in [("old_", old), ("new_", r)]
                    for f in (
                        "short_deg",
                        "error_deg",
                        "late_deg",
                        "peak_wz",
                        "peak_heading",
                        "max_xy",
                        "rl_20n",
                        "all_n",
                        "active_s",
                    )
                },
            )
        )
    print(
        stage,
        len(result),
        sum(r["held"] for r in result),
        *(sum(r[p + "within_one"] for r in result) for p in ["orig_", ""]),
        sum(r["within_two"] for r in result),
        *(max(r[p + "worst"] for r in result) for p in ["orig_", ""]),
        flush=True,
    )
    return result


if __name__ == "__main__":
    stage = sys.argv[1]
    path = BASE / ("small_" + stage + ".csv")
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        a = list(pool.map(run_one, grid(stage)))
    tl.table(path, a)
    tl.table(BASE / ("small_" + stage + "_comparison.csv"), audit(stage, rows(path)))
