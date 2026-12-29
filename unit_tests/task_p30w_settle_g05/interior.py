"""Check a prospective yaw-rate violation inside the second turn before terminal braking."""

from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from sustained_release import Sustained
from last_hold import simulate
from rate_preview import response, yaw_rate, DT, CONDITIONS
from review import BASE, check, rows
from guard_review import detail
from joint_guard import data
from measure import tl

SWEEP = {
    "local": None,
    "queue": 0.0,
    "midpoint": 0.5 * DT,
    "interval": DT,
    "double": 2 * DT,
}
CASES = tuple((-1, mu, r, 163, 1, 50) for r in (1.3, -1.3) for mu in (0.5, 0.7, 0.9))


def signal(name, sign, prior, current):
    if name not in SWEEP:
        raise ValueError(name)
    length = SWEEP[name]
    return length is not None and bool(response(sign, prior, current, False, length))


class Alert(Sustained):
    interior_steps = 0

    def next(self, tick, omega, down, cancel=False):
        cmd = super().next(tick, omega, down, cancel)
        if (
            cmd
            and self.plan is not None
            and not self.controller.imminent
            and abs(cmd) == self.plan.ceiling
        ):
            current = np.array([omega[2], yaw_rate(omega, down)])
            if signal(self.look, np.sign(cmd), self.controller.prior, current):
                self.controller.imminent = True
                self.interior_steps += 1
        return cmd


@lru_cache(None)
def variant(name):
    if name not in SWEEP:
        raise ValueError(name)
    return type("PreBrake", (Alert,), dict(look=name))


def trial(task):
    name, label, k = task
    return simulate((label, k), variant(name), name=name)


def verify(a):
    ref = detail(data(BASE / "quantum_mirror"))
    check(len(a) == len(SWEEP) * len(CONDITIONS) * len(CASES), "coverage")
    results = []
    for name in SWEEP:
        g = detail([r for r in a if r["version"] == name])
        check(set(g) == set(product(CONDITIONS, CASES)), "test grid")
        for key, r in g.items():
            check(
                all(
                    ref[key][f] == r[f]
                    for f in (
                        "prior_sha",
                        "target_deg",
                        "first_error",
                        "gap_turn",
                        "internal_goal",
                    )
                ),
                "trajectory changed before restart",
            )
        out = dict(
            name=name,
            count=len(g),
            changed=sum(
                r["final_mit"] != ref[key]["final_mit"] for key, r in g.items()
            ),
            failed=sum(int(r["extended_failed"]) for r in g.values()),
            **{
                f: max(abs(float(r[f])) for r in g.values())
                for f in (
                    "cycle_wz",
                    "cycle_psi_dot",
                    "short_error",
                    "error",
                    "late_error",
                    "max_xy",
                    "cycle_rl_20n",
                    "cycle_all_n",
                    "final_peak",
                    "max_delta",
                )
            },
        )
        results.append(out)
        print(
            name,
            out["changed"],
            out["failed"],
            *(
                round(out[f], 6)
                for f in (
                    "cycle_wz",
                    "cycle_psi_dot",
                    "late_error",
                    "cycle_rl_20n",
                    "max_delta",
                )
            ),
            flush=True,
        )
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(27) as pool:
        a = list(pool.map(trial, product(SWEEP, CONDITIONS, CASES)))
    path = BASE / "interior.csv"
    tl.table(path, a)
    tl.table(BASE / "interior-summary.csv", verify(rows(path)))
