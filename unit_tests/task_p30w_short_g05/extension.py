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
import numpy as np
from transition import Transition, DT
from core_v01.controller import SIDE, REF


class Engagement(Transition):
    """First-cycle isolated RL vs diagonal extension compensator ablation."""

    correct_extension = True

    def __init__(self, label):
        self.style, self.legs, self.period = label.split("_")
        super().__init__()

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if not self.correct_extension or not self.active or self.rested or self.age > 1:
            return u
        for i in [2] if self.legs == "rear" else [1, 2]:
            j = i + 8
            alpha = q[i] - REF[i]
            t = q[i + 4]
            b = t + q[j]
            jac = -0.32 * np.cos(alpha) * np.sin(b)
            if jac <= 0:
                continue
            abduction = (
                -(
                    0.32 * (np.cos(t) + np.cos(b)) * np.sin(alpha)
                    + SIDE[i] * 0.21279 * np.cos(alpha)
                )
                * dq[i]
            )
            ext = max(0.0, dq[j])
            if self.style == "net":
                ext = max(0.0, ext + min(0.0, abduction) / jac)
            if self.style == "oppose":
                ext = min(ext, max(0.0, -abduction) / jac)
            if self.style == "ref":
                ext = max(0.0, (u[j, 0] - q[j] - 0.002 * dq[j]) / DT)
            damp = DT / 2 if self.period == "half" else u[j, 4] / u[j, 3]
            u[j, 0] -= damp * ext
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
        "_".join(v)
        for v in product(
            ["net", "oppose", "speed", "ref"],
            ["rear", "diagonal"],
            ["half", "impedance"],
        )
    ]
    with ProcessPoolExecutor(max_workers=14) as ex:
        rr = list(ex.map(run, product(names, cases("failure"))))
    rr.sort(key=lambda v: -len(v))
    tl.table(Path(sys.argv[1]), rr)
    for v in rr:
        if v["wheel_limit"] is None:
            v["wheel_limit"] = 1
    show(rr)
