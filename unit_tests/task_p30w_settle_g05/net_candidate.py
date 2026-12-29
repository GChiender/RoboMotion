"""Delayed sensor, signed two-leg turns for simulation. No hardware or optimization."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import heading_total as h
from heading_total import DT, Approach, ROOT, tl
from net_terminal import CASE, scenarios


def stop_now(rate, remaining):
    """At constant current heading speed a further whole tick would be farther away."""
    return rate >= Approach.terminal and remaining <= 0.5 * DT * rate


class TickRoute(h.Route):
    def next(self, tick, omega, down, cancel=False):
        cmd = super().next(tick, omega, down, cancel)
        a = self.plan
        if (
            cmd
            and a is not None
            and stop_now(a.sign * a.last, a.sign * (a.target - a.angle))
        ):
            a.ticks -= 1
            a.status = "released"
            return self._stop("released")
        return cmd


def develop(group):
    return scenarios(group)


def simulate(k, path=None):
    # One simulator per process. Only substitute the planner for a single
    # evaluation. All raw measurements and thresholds stay with the first run.
    with patch.object(h, "Route", TickRoute):
        return h.turn(k, path)


def run(folder, workers, labels):
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for label in labels:
            ids = develop(label)
            for start in range(0, len(ids), 360):
                data = list(pool.map(simulate, ids[start : start + 360]))
                tl.table(
                    folder / f"{label}_{start:04d}.csv",
                    sorted(data, key=lambda r: -len(r)),
                )
                good = [r for r in data if r["status"] == "released"]
                print(
                    label,
                    start,
                    len(data),
                    sum(x["failed"] for x in data),
                    *[
                        round(max(abs(r[n]) for r in good), 6)
                        for n in "first_error short_error error cycle_wz cycle_psi_dot max_xy".split()
                    ]
                    if good
                    else [],
                    flush=True,
                )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
