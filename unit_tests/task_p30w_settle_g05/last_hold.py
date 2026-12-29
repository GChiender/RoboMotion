"""Delay a prospective release by at most one command interval. Simulation only."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch
import numpy as np
import full_imu, independent
from last_window import Gate, DT, Approach
from pair_rule import model
from stand_guard import row, problems
from delay_check import delayed, CONDITIONS
from review import BASE, rows, check
from guard_review import detail
from turning_back import CASES
from measure import tl


def keep(sign, remaining, rate, forecast):
    """Proceed only when a full tick fits and the prior hips predict spring-back."""
    if (
        forecast is None
        or sign not in (-1, 1)
        or not np.isfinite([remaining, rate, forecast]).all()
    ):
        return False
    left = sign * remaining
    speed = sign * rate
    progress = speed * DT
    rebound = -sign * forecast
    return bool(
        Approach.terminal <= speed <= Approach.ceiling
        and progress < left <= 1.5 * progress
        and left + rebound > 1.5 * progress
    )


class Candidate(Gate):
    """Use a single terminal interval before committing the first zero. Never restart."""

    held = None
    criterion = staticmethod(keep)

    def _stop(self, status):
        a = self.plan
        if (
            status == "released"
            and self.held is None
            and a is not None
            and a.ticks + 1 < a.timeout
            and a.ticks > 0
            and self.criterion(
                a.sign, a.target - a.angle, a.last, self.controller.hip_forecast
            )
        ):
            self.held = self.count - 1
            # Both release proposals go through this hook. Wait for their
            # common caller before emitting any command for the current tick.
            return 0.0
        return super()._stop(status)

    def next(self, tick, omega, down, cancel=False):
        cmd = super().next(tick, omega, down, cancel)
        if self.held is None or self.status != "running":
            return cmd
        a = self.plan
        if self.held == tick:
            a.ticks += 1
            a.status = "running"
            a.previous = a.terminal
            self.controller.imminent = True
            return a.sign * a.terminal
        # The next normal sensor update took place before this point, even
        # if the previous rate reversed. Invalid or stale data already stopped.
        a.ticks -= 1
        a.status = "released"
        self.controller.imminent = False
        return self._stop("released")


def simulate(item, route=Candidate, method="clock", name="hold"):
    label, k = item
    with (
        patch.object(full_imu, "Braked", model(method)),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        d, p, info = full_imu.motion(k, tail=500, route=route)
    check(p.held is None or p.held + 1 == p.off, "invalid release shift")
    return row((name, label, k), d, p, info)


def review(a, name="hold"):
    old = detail(rows(BASE / "last_state" / "episodes.csv"))
    new = detail(a)
    check(
        len(a) == len(old)
        and set(new) == set(old)
        and all(r["version"] == name for r in a),
        "changed cases",
    )
    changed = []
    for k, r in new.items():
        ref = old[k]
        problems(r)
        check(
            all(
                ref[f] == r[f]
                for f in (
                    "prior_sha",
                    "first_s",
                    "first_error",
                    "gap_turn",
                    "internal_goal",
                    "target_deg",
                )
            ),
            "changed prefix",
        )
        ticks = (float(r["active_s"]) - float(ref["active_s"])) / DT
        if abs(ticks) < 1e-9:
            check(r["final_mit"] == ref["final_mit"], "unexplained difference")
        else:
            check(abs(ticks - 1.0) < 1e-9, "interval")
            changed.append(k)
    print(
        name,
        len(changed),
        sum(int(r["extended_failed"]) for r in a),
        *(
            round(max(abs(float(r[f])) for r in a), 5)
            for f in ["short_error", "error", "late_error", "window_v", "late_last_ms"]
        ),
    )
    return changed


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        a = list(pool.map(simulate, product(CONDITIONS, CASES)))
    f = BASE / "last_hold.csv"
    tl.table(f, a)
    review(rows(f))
