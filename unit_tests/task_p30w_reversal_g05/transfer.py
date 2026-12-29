import sys
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
from bridge import Bridge
from fixed_cases import schedule, tl, ZERO
from scan_join import finish
from check_grid import warm
import numpy as np


def run(job):
    name, r, n = job
    w = deepcopy(WORLD[r, n])
    w.controller.variant = name
    _, b, c = schedule("step", r, 150, 1, -1, 150)
    return dict(name=name, rate=r, n=n, **finish(w, b, c))


if __name__ == "__main__":
    WORLD = {}
    for r in [-1.3, 1.3]:
        w = warm(0.9, schedule("step", r, 150, 1, -1, 150)[0][:-1], Bridge)
        for n in range(150, 174):
            if n > 150:
                w.step([0, 0, r])
            u = deepcopy(w)
            u.step(ZERO)
            WORLD[r, n] = u
    names = sys.argv[2:]
    with ProcessPoolExecutor(max_workers=12) as ex:
        rr = list(
            ex.map(
                run,
                product(names, [-1.3, 1.3], [150, 154, 156, 159, 161, 165, 166, 168]),
            )
        )
    tl.table(Path(sys.argv[1]), rr)
    for name in names:
        a = [v for v in rr if v["name"] == name]
        print(
            name,
            sum(v["stopped"] != 1 for v in a),
            sum(v["clips"] > 0 for v in a),
            sum(v["wheel_limit"] > 0 for v in a),
            np.round(
                [
                    np.mean([abs(v["error"]) for v in a if v["stopped"]]),
                    max(abs(v["error"]) for v in a if v["stopped"]),
                    *[v["error"] or 0 for v in a if v["n"] == 150],
                    max(v["peak_xy_m"] for v in a),
                ],
                3,
            ),
        )
