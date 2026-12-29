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
from transition import Transition, Q_STAND, _smooth


class Engagement(Transition):
    def __init__(self, label):
        self.rise, self.axes = label.split("_")
        super().__init__()

    def _analytic(self, *args):
        u = super()._analytic(*args)
        if self.active and not self.rested and self.age < 1:
            factor = {
                "half": _smooth(2 * self.age),
                "cycle": _smooth(self.age),
                "late": _smooth(2 * self.age - 1),
            }[self.rise]
            s = {"all": slice(12), "abduction": slice(4), "pitch": slice(4, 12)}[
                self.axes
            ]
            u[s, 0] = Q_STAND[s] + factor * (u[s, 0] - Q_STAND[s])
        return u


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
        a + "_" + b
        for a, b in product(["half", "cycle", "late"], ["all", "abduction", "pitch"])
    ]
    with ProcessPoolExecutor(max_workers=14) as ex:
        rr = list(ex.map(run, product(names, cases("failure"))))
    rr.sort(key=lambda v: -len(v))
    tl.table(Path(sys.argv[1]), rr)
    for v in rr:
        if v["wheel_limit"] is None:
            v["wheel_limit"] = 1
    show(rr)
