from brake_contact import BrakeContact
from core_v03.controller import DT, _smooth
from fixed_cases import schedule, ZERO, tl
from check_grid import warm
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from baseline.short_history import observe
import sys


class Trial(BrakeContact):
    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if self.active and self.ramped and not self.rested:
            tag = self.tag
            if tag.startswith("delayed"):
                e = _smooth(self.age - 1)
            elif tag.startswith("early"):
                e = 1 - _smooth(self.age - 1)
            elif tag.startswith("rising"):
                e = _smooth(self.age)
            else:
                e = 1.0
            x, y = self.drift
            alpha = DT * e * (omega[2] if "gyro" in tag else wz if "cmd" in tag else 0)
            a, b = np.cos(alpha), np.sin(alpha)
            self.drift[0] = x * a + y * b
            self.drift[1] = y * a - x * b
            if "leak" in tag:
                self.drift *= np.exp(-DT * e * f)
            if "relax" in tag:
                self.drift *= np.exp(-DT * e * abs(wz))
            if "lat" in tag:
                self.drift[0] = x
            if "lon" in tag:
                self.drift[1] = y
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)


def run(job):
    tag, g = job
    w = deepcopy(INIT[g])
    c = Trial()
    c.__dict__.update(vars(w.controller))
    c.tag = tag
    w.controller = c
    a, b, d = schedule("smooth", -1.3, 250, g, 1, 250)
    try:
        r = observe(w, b, d)
    except ValueError as ex:
        if str(ex) != "unexpected contact":
            raise
        r = dict(stopped=0, outcome="unexpected contact", wheel_limit=None, clips=None)
    return dict(tag=tag, g=g, **r)


def main(path, groups, cls=Trial):
    global INIT, Trial
    Trial = cls
    seq = schedule("smooth", -1.3, 250, 0, 1, 250)[0]
    w = warm(0.9, seq, BrakeContact)
    INIT = {}
    for g in range(1, 17):
        w.step(ZERO)
        INIT[g] = deepcopy(w)
    with ProcessPoolExecutor(max_workers=8) as e:
        rr = list(e.map(run, product(groups, range(1, 17))))
    rr.sort(key=lambda r: -len(r))
    tl.table(Path(path), rr)
    show(rr, groups)


def show(rr, groups):
    for tag in groups:
        r = [row for row in rr if row["tag"] == tag]
        s = [row for row in r if str(row["stopped"]) == "1"]
        print(
            tag,
            len(r) - len(s),
            sum(bool(int(v["clips"] or 0) or int(v["wheel_limit"] or 0)) for v in r),
            *[
                f"{np.mean(z):.3f}/{max(z):.3f}"
                for k in ("peak_xy_m", "error", "rl_peak480_n", "rl_peak_full_n")
                if (
                    z := [
                        abs(float(v[k]))
                        for v in s
                        if int(v["g"]) in [4, 6, *range(10, 17)]
                    ]
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
