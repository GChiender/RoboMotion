"""Closed-loop diagnostics. All candidates leave request caps, terminal holds and goals fixed."""

from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import numpy as np
import heading_total as route
from heading_total import DT, Approach, ROOT, BASE, tl, rows
from reverse import brake_arc

CASE = (-1, 0.88, -1.3, 181, 1, 15)


class Crossing(Approach):
    def distance(self, speed):
        return 0.0

    def next(self, omega, gravity, *, cancel=False):
        command = super().next(omega, gravity, cancel=cancel)
        if command:
            rate = self.sign * self.last
            left = self.sign * (self.target - self.angle)
            if rate >= self.terminal and left <= self.distance(rate):
                self.status = "released"
                self.ticks -= 1
                return 0.0
        return command


class ClosestTick(Crossing):
    def distance(self, speed):
        return 0.5 * DT * speed


class Reference(Crossing):
    def distance(self, speed):
        return brake_arc(speed)


class Stop(Crossing):
    def distance(self, speed):
        return 1.5 * DT * speed


@contextmanager
def use(planner):
    original = route.Approach
    try:
        route.Approach = planner
        yield
    finally:
        route.Approach = original


def scenarios(group):
    if group == "single":
        return [CASE]
    if group == "side":
        return [
            (-1, mu, z, n, g, m)
            for mu, z, n, g, m in product(
                (0.88, 0.9), [-1.3, 1.3], (180, 181, 182), [1], range(13, 18)
            )
        ]
    if group == "worst":
        D = [r for f in sorted((BASE / "net").glob("reverse*.csv")) for r in rows(f)]
        top = sorted(
            D, key=lambda r: -max(abs(float(r[k])) for k in ("short_error", "error"))
        )[:60]
        return [
            (
                int(r["sign"]),
                float(r["mu"]),
                float(r["r"]),
                int(r["n"]),
                int(r["g"]),
                int(r["m"]),
            )
            for r in top
        ]
    return route.programs(group)


def run(job):
    name, k, dest = job
    with use(globals()[name]):
        return dict(rule=name, **route.turn(k, dest / name if dest else None))


if __name__ == "__main__":
    dest = ROOT / sys.argv[1]
    dest.mkdir(exist_ok=False)
    names = sys.argv[4:]
    if sys.argv[3] == "single":
        for name in names:
            (dest / name).mkdir()
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        results = list(
            pool.map(
                run,
                product(
                    names,
                    scenarios(sys.argv[3]),
                    [dest if sys.argv[3] == "single" else None],
                ),
            )
        )
    tl.table(dest / "results.csv", sorted(results, key=lambda x: -len(x)))
    for name in names:
        a = [r for r in results if r["rule"] == name]
        b = [r for r in a if r["status"] == "released"]
        print(
            name,
            len(b),
            sum(r["failed"] for r in a),
            *[
                round(float(max(abs(r[k]) for r in b)), 5)
                for k in (
                    "first_error",
                    "short_error",
                    "error",
                    "active_s",
                    "cycle_wz",
                    "max_xy",
                )
            ],
            round(np.mean([abs(r["error"]) for r in b]), 5),
        )
