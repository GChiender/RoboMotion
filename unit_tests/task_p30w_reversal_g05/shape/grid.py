"""Cross-check right-right shaped restarts against the frozen high-speed sweep."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import sys
from pathlib import Path
from washout import Washout
from check_grid import warm
from fixed_cases import schedule, tl, ZERO
from scan_join import finish


def task(job):
    tag, mu, gaps = job
    w = warm(mu, schedule("smooth", -1.3, 250, 0, 1, 250)[0], Washout)
    w.controller.tag = tag
    out = []
    for g in range(1, max(gaps) + 1):
        w.step(ZERO)
        if g in gaps:
            _, b, d = schedule("smooth", -1.3, 250, g, 1, 250)
            out.append(dict(tag=tag, mu=mu, gap=g, **finish(deepcopy(w), b, d)))
    return out


if __name__ == "__main__":
    groups = sys.argv[2:]
    with ProcessPoolExecutor(max_workers=8) as e:
        rr = [
            v
            for sub in e.map(
                task,
                (
                    (tag, mu, range(i, i + 5))
                    for tag in groups
                    for mu in (0.5, 0.7, 0.9)
                    for i in range(1, 46, 5)
                ),
            )
            for v in sub
        ]
    tl.table(Path(sys.argv[1]), rr)
    for tag in groups:
        r = [v for v in rr if v["tag"] == tag]
        print(
            tag,
            len(r),
            sum(not v["stopped"] for v in r),
            sum(v["clips"] > 0 for v in r),
            sum(v["wheel_limit"] > 0 for v in r),
            max(v["peak_xy_m"] for v in r),
            max(abs(v["error"]) for v in r if v["stopped"]),
        )
