"""One request tick idle. Change the pre-reversal gait phase without any fitting."""

from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import sys
import numpy as np
from fixed_cases import schedule, tl, ZERO
from scan_join import finish
from brake_contact import BrakeContact
from joined import Joined as Integrated
from check_grid import warm


def sample(data):
    mu, r, ns, limit = data
    a, b, c = schedule("step", r, 150, 1, -1, 150)
    assert a[-1] == 0 and len(a) == 151 and np.all(a[:-1] == r)
    start = warm(mu, a[:-1], Integrated)
    out = []
    n = 150
    for pre in ns:
        while n < pre:
            start.step([0.0, 0.0, r])
            n += 1
        assert start.controller.gap == 0 and start.tick == (65 + pre) * 40
        prefix = deepcopy(start)
        prefix.step(ZERO)
        seq = b if limit == 150 else np.r_[b[:limit], np.zeros(75)]
        for branch in ("brake_contact", "integrated"):
            w = deepcopy(prefix)
            if branch == "brake_contact":
                ctl = BrakeContact()
                ctl.__dict__.update(vars(w.controller))
                w.controller = ctl
            d = finish(w, seq, limit)
            out.append(
                dict(mu=mu, rate=r, pre_ticks=n, duration=limit, branch=branch, **d)
            )
    return out


if __name__ == "__main__":
    tasks = [
        (mu, r, range(i, i + 6), 150)
        for mu, r, i in product([0.5, 0.7, 0.9], [-1.3, 1.3], range(150, 174, 6))
    ]
    tasks += [
        (0.9, r, [150], m)
        for r, m in product([-1.3, 1.3], [25, 50, 75, 100, 125, 175, 200])
    ]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = [r for block in pool.map(sample, tasks) for r in block]
    tl.table(Path(sys.argv[1]), rows)
    for branch in ("brake_contact", "integrated"):
        for long in [True, False]:
            s = [
                v
                for v in rows
                if v["branch"] == branch and (v["duration"] == 150) == long
            ]
            errs = [abs(r["error"]) for r in s if r["stopped"] == 1]
            print(
                branch,
                long,
                len(errs),
                len(s),
                sum(r["clips"] > 0 for r in s),
                sum(r["wheel_limit"] > 0 for r in s),
                np.round([np.mean(errs), max(errs), max(v["peak_xy_m"] for v in s)], 4),
            )
