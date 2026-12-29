from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from copy import deepcopy
from itertools import product
import sys
import numpy as np
from probe import Log
from check_grid import warm
from fixed_cases import schedule, tl, ZERO
from scan_join import finish
from compare_control import Reverse


def segment(task):
    mu, r, gaps, mode = task
    w = warm(mu, schedule("step", r, 150, 0, -1, 150)[0], Reverse)
    w.controller.strategy = mode
    results = []
    for i in range(1, max(gaps) + 1):
        w.step(ZERO)
        if i not in gaps:
            continue
        v = Log(deepcopy(w))
        _, b, c = schedule("step", r, 150, i, -1, 150)
        d = finish(v, b, c)
        g, k, e, a, y, u = np.array(v.track).T
        results.append(
            dict(
                variant=mode,
                mu=mu,
                rate=r,
                gap=i,
                gyro=max(abs(g)),
                wpeak=max(u),
                boost=max(abs(k)),
                accepted=np.degrees(0.02 * a.sum()),
                **d,
            )
        )
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=10) as ex:
        rr = [
            v
            for part in ex.map(
                segment,
                product(
                    (0.5, 0.7, 0.9),
                    (-1.3, 1.3),
                    [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)],
                    sys.argv[2:],
                ),
            )
            for v in part
        ]
    tl.table(Path(sys.argv[1]), rr)
    for m in sys.argv[2:]:
        for r in (-1.3, 1.3):
            rows = [v for v in rr if v["rate"] == r and v["variant"] == m]
            print(
                m,
                r,
                "bad",
                sum(v["stopped"] != 1 for v in rows),
                "clip",
                sum(v["clips"] > 0 for v in rows),
                "touch",
                sum(v["wheel_limit"] > 0 for v in rows),
                np.round(
                    [
                        max(abs(v[k] or 0) for v in rows)
                        for k in ["error", "gyro", "peak_xy_m"]
                    ],
                    3,
                ),
            )
