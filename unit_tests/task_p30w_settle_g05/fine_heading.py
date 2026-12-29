"""Test transfer of delayed braking to isolated 60-degree turns without fitting any gains."""

from itertools import product
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys, numpy as np
import independent
from last_window import final_window
from sustained_release import qualifies
from interior import signal, yaw_rate
from pair_rule import model
from from_stand import Braked, sim, classify
from imu_quadrature import measure, TestStand
from review import BASE, check, rows, close
from delay_check import delayed, CONDITIONS
from measure import tl

INPUTS = tuple(product(CONDITIONS, (0.5, 0.7, 0.9), (-60, 60)))


class Single(TestStand):
    older = None
    held = False
    data_at_zero = None

    def next(self, tick, omega, down, cancel=False):
        live = self.status == "running"
        z = super().next(tick, omega, down, cancel)
        if not live or self.status not in ("running", "released"):
            return z
        h = self.controller.hip_forecast
        if self.status == "released" and not self.held:
            left = self.sign * (self.target - self.angle)
            self.data_at_zero = [
                np.degrees(left),
                self.sign * self.last,
                -np.degrees(self.sign * h),
                -np.degrees(self.sign * self.older),
            ]
            if (
                self.ticks > 0
                and self.ticks + 1 < self.timeout
                and qualifies(
                    self.sign, self.target - self.angle, self.last, h, self.older
                )
            ):
                self.held = True
                self.status = "running"
                self.previous = self.terminal
                self.ticks += 1
                z = self.sign * self.terminal
        elif self.held and z:
            self.ticks -= 1
            self.status = "released"
            z = 0.0
        if z:
            imminent = final_window(self.target, self.angle)
            if not imminent and abs(z) == self.ceiling:
                imminent = signal(
                    "midpoint",
                    self.sign,
                    self.controller.prior,
                    np.array([omega[2], yaw_rate(omega, down)]),
                )
            self.controller.imminent = imminent
            self.older = h
        else:
            self.controller.imminent = False
        return z


def transfer(w, target, control=Single):
    plans = []

    def create(goal, controller):
        p = control(goal, controller)
        plans.append(p)
        return p

    r, d = measure(w, target, 500, cls=create)
    p = plans[0]
    if control == TestStand:
        extra = dict(held=0, left="", velocity="", recent="", older="")
    else:
        check(p.data_at_zero is not None, "no release observation")
        extra = dict(
            held=int(p.held),
            **dict(
                zip(
                    ("left", "velocity", "recent", "older"), p.data_at_zero, strict=True
                )
            ),
        )
    return r, d, extra


def score(r):
    worst = max(abs(float(r[k])) for k in ("short_deg", "error_deg", "late_deg"))
    ok = classify(r) == "ok" and int(r["quiet10000"]) == 1
    return dict(
        worst=worst,
        within_one=int(ok and worst <= 1.0),
        within_two=int(ok and worst <= 2.0),
    )


def record(task):
    name, label, mu, target = task
    if name not in ("original", "transfer"):
        raise ValueError(name)
    with (
        patch.object(independent, "World", delayed(independent.World, label)),
        independent.setup({}, None, 500),
    ):
        w = sim.warm(mu, [], Braked if name == "original" else model("clock"))
        r, d, extra = transfer(w, target, TestStand if name == "original" else Single)
    return dict(
        method=name, label=label, mu=mu, target=target, **r, **extra, **score(r)
    )


def compare(r, ref):
    check(r["sha"] == ref["sha"], "MIT changed")
    for f in "target active_s at_zero short_deg error_deg late_deg final_deg peak_wz peak_heading rl_n rl_20n max_xy imu_deg estimate_bias".split():
        close(float(r[f]), float(ref[f]), f)


def explain(a):
    bank = {
        (lab, float(r["mu"]), int(r["target"])): r
        for lab in CONDITIONS
        for r in rows(BASE / "stand200" / (lab + ".csv"))
        if r["pair"] == "0" and abs(int(r["target"])) == 60
    }
    check(
        len(a) == len(INPUTS) == len(bank)
        and set((r["label"], float(r["mu"]), int(r["target"])) for r in a)
        == set(INPUTS),
        "incomplete",
    )
    for name, d in [("original", list(bank.values())), ("transfer", a)]:
        print(
            name,
            len(d),
            sum(score(r)["within_two"] for r in d),
            sum(score(r)["within_one"] for r in d),
            *(
                round(max(abs(float(r[f])) for r in d), 5)
                for f in (
                    "short_deg",
                    "error_deg",
                    "late_deg",
                    "peak_heading",
                    "rl_20n",
                    "max_xy",
                )
            ),
            flush=True,
        )
    return bank


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        a = list(pool.map(record, [("transfer", *k) for k in INPUTS]))
    path = BASE / "stand_transfer.csv"
    tl.table(path, a)
    explain(rows(path))
