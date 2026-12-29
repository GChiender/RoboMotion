"""Isolate gait engagement and touchdown; keep torque protection and raw command."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from copy import deepcopy
import sys
from baseline.short_history import observe
from check_grid import warm
from trials import cases, show
from fixed_cases import schedule, tl, ZERO
from extension import Engagement as Extension
from impact.lift import correct_lift


class Engagement(Extension):
    def __init__(self, label):
        self.arc, extension = label.split("+")
        self.options = ("tau",) if self.arc != "cushion" else ("hold",)
        super().__init__(extension)

    def _direct_lift(self, u, omega, q):
        if self.rested:
            super()._direct_lift(u, omega, q)
            return
        correct_lift(
            self, u, omega, q, self.arc, rate_scale=True, rear_only=self.arc == "causal"
        )


def run(task):
    variant, (sh, mu, r, n, g, s, m) = task
    w = deepcopy(START[sh, g])
    c = Engagement(variant)
    c.__dict__.update(vars(w.controller))
    w.controller = c
    a, b, d = schedule(sh, r, n, g, s, m)
    record = dict(branch=variant, shape=sh, mu=mu, w=r, n=n, pause=g, sign=s, m=m)
    try:
        return dict(**record, **observe(w, b, d))
    except ValueError as e:
        if str(e) != "unexpected contact":
            raise
        return dict(
            **record,
            outcome="unexpected_contact",
            stopped=None,
            clips=int(w.saturation.sum()),
            wheel_limit=None,
        )


if __name__ == "__main__":
    START = {}
    for sh, n in (("step", 150), ("smooth", 250)):
        w = warm(0.9, schedule(sh, -1.3, n, 0, 1, n)[0])
        for g in range(1, 17):
            w.step(ZERO)
            START[sh, g] = deepcopy(w)
    names = [
        "+".join(v)
        for v in product(
            ["causal", "takeoff", "cushion"],
            ["speed_diagonal_half", "net_diagonal_impedance"],
        )
    ]
    with ProcessPoolExecutor(max_workers=14) as ex:
        rr = list(
            ex.map(run, product(names, [k for k in cases("failure") if k[0] == "step"]))
        )
    rr.sort(key=lambda v: -len(v))
    tl.table(Path(sys.argv[1]), rr)
    for v in rr:
        if v["wheel_limit"] is None:
            v["wheel_limit"] = 1
    show(rr)
