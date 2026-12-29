from check_grid import warm
from restart_map import yaw
from damp import Damp as Limited, AimPlan
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from fixed_cases import tl
from pathlib import Path
import numpy as np, sys
from copy import deepcopy


def run(job):
    cap, mu, r, n, durations, h, e = job
    w = warm(mu, [], Limited)
    w.controller.ceiling = cap
    w.controller.k = h
    w.controller.soften = e
    for z in [r] * n + [0.0]:
        w.step([0.0, 0.0, z])
    base = w
    result = []
    for m in durations:
        w = deepcopy(base)
        peaks = []
        w.contact_callback = lambda model, d: peaks.append(abs(d.qvel[5]))
        target = -r * 0.02 * m
        plan = AimPlan(target)
        plan.ceiling = cap
        plan.horizon = cap / 5
        y = [yaw(w.data)]
        prev = 0.0
        pre = 0
        while cmd := plan.next(w.gyro, w.down):
            w.step([0.0, 0.0, cmd])
            pre += int(max(abs(w.controller.pre)) >= 15.0)
            prev = cmd
            y.append(yaw(w.data))
        end = w.data.qvel[5]
        for _ in range(75):
            w.step([0.0, 0.0, 0.0], "stand")
            y.append(yaw(w.data))
        y = np.degrees(np.unwrap(y) - y[0])
        result.append(
            dict(
                h=h,
                e=e,
                cap=cap,
                mu=mu,
                r=r,
                n=n,
                m=m,
                t=plan.ticks * 0.02,
                state=plan.status,
                v=max(peaks),
                err=np.median(y[-26:-1]) - np.degrees(target),
                est=np.degrees(plan.angle) - y[-76],
                tail=np.median(y[-26:-1]) - y[-76],
                end=end,
                prev=prev,
                clips=w.saturation.sum(),
                pre=pre,
            )
        )
    return result


if __name__ == "__main__":
    jobs = [
        (c, mu, r, n, [25, 50, 150], h, e)
        for c, mu, r, n, h, e in product(
            [0.8, 0.7], [0.5, 0.7, 0.9], [-1.3, 1.3], [150, 156, 168], [3, 6], [True]
        )
    ]
    with ProcessPoolExecutor(14) as p:
        rows = [r for rr in p.map(run, jobs) for r in rr]
    tl.table(Path(sys.argv[1]), rows)
    for c, h, e in product([0.8, 0.7], [3, 6], [True]):
        group = [r for r in rows if (r["cap"], r["h"], r["e"]) == (c, h, e)]
        print(
            c,
            h,
            e,
            sum(abs(r["err"]) > 2 for r in group),
            np.round(
                [
                    max(r["v"] for r in group),
                    max(r["clips"] for r in group),
                    max(abs(r["err"]) for r in group),
                    np.mean([abs(r["err"]) for r in group]),
                    sum(r["state"] != "released" for r in group),
                ],
                2,
            ),
        )
