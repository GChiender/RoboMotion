from check_grid import warm
from first_impl import Limited
from joined import Joined
from scan_join import finish
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from fixed_cases import tl
from restart_map import yaw
from pathlib import Path
import numpy as np, sys


def run(job):
    ceiling, mu, r = job
    w = warm(mu, [], Limited)
    w.controller.ceiling = ceiling
    peaks = []
    w.contact_callback = lambda m, d: peaks.append(abs(d.qvel[5]))
    for z in [r] * 150 + [0.0]:
        w.step([0.0, 0.0, z])
    begin = max(peaks)
    peaks.clear()
    out = finish(w, np.r_[[-r] * 150, np.zeros(75)], 150)
    return dict(cap=ceiling, mu=mu, rate=r, prefix=begin, second=max(peaks), **out)


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as p:
        rows = list(
            p.map(
                run,
                product([1.3, 1.2, 1.1, 1.0, 0.9, 0.8], [0.5, 0.7, 0.9], [-1.3, 1.3]),
            )
        )
    tl.table(Path(sys.argv[1]), rows)
    for s in rows:
        print(
            *[
                round(s[k], 3)
                for k in [
                    "cap",
                    "mu",
                    "rate",
                    "prefix",
                    "second",
                    "second_deg",
                    "clips",
                    "pre",
                    "stopped",
                ]
            ]
        )
