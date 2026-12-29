from concurrent.futures import ProcessPoolExecutor
import numpy as np
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
from check_grid import warm
from fixed_cases import schedule, tl, ZERO
from phase_ablation import Reverse
from restart_map import yaw
from scan_join import finish


class Log:
    def __init__(self, source):
        self.w = source
        self.track = []

    def __getattr__(self, k):
        return getattr(self.w, k)

    def step(self, cmd, mode):
        u = self.w.step(cmd, mode)
        c = self.w.controller
        self.track.append(
            (
                self.w.gyro[2],
                c.boost,
                c.debt,
                c.velocity[2],
                yaw(self.w.data),
                max(abs(u[12:, 1])),
            )
        )
        return u


def run(job):
    rate, gap, name = job
    w = Log(deepcopy(cache[rate, gap]))
    w.controller.strategy = name
    a, b, c = schedule("step", rate, 150, gap, -1, 150)
    r = finish(w, b, c)
    g, k, e, v, y, uw = np.array(w.track).T
    return dict(
        rate=rate,
        g=gap,
        variant=name,
        gyro=max(abs(g)),
        peak=max(abs(k)),
        wheel=max(uw),
        last=k[min(len(k) - 1, 149)],
        debt=np.degrees(e[min(149, len(e) - 1)]),
        accepted=np.degrees(0.02 * sum(v)),
        tail=np.degrees(np.unwrap(y)[-1] - np.unwrap(y)[min(149, len(y) - 1)]),
        **r,
    )


if __name__ == "__main__":
    cache = {}
    for rate in [-1.3, 1.3]:
        w = warm(0.9, schedule("step", rate, 150, 0, -1, 150)[0], Reverse)
        for i in range(1, 14):
            w.step(ZERO)
            cache[rate, i] = deepcopy(w)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(run, product([-1.3, 1.3], [1, 4, 8, 12], sys.argv[2:])))
    tl.table(Path(sys.argv[1]), rows)
    for r in rows:
        if r["g"] != 1:
            continue
        print(
            r["rate"],
            r["variant"],
            r["stopped"],
            r["clips"],
            *[
                round(r[k] or 0, 3)
                for k in [
                    "error",
                    "debt",
                    "tail",
                    "gyro",
                    "wheel",
                    "peak",
                    "last",
                    "peak_xy_m",
                ]
            ],
        )
