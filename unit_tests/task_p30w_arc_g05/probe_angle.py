from check_grid import warm
from restart_map import yaw
from first_impl import Limited, AimPlan
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from fixed_cases import tl
from pathlib import Path
import numpy as np, sys
from copy import deepcopy


def run(job):
    cap, mu, r, n, durations = job
    w = warm(mu, [], Limited)
    w.controller.ceiling = cap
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
        (c, mu, r, n, [25, 50, 150] if n == 150 else [50, 150])
        for c, mu, r, n in product(
            [0.8, 0.7], [0.5, 0.7, 0.9], [-1.3, 1.3], [150, 156, 168]
        )
    ]
    with ProcessPoolExecutor(15) as p:
        rows = [r for rr in p.map(run, jobs) for r in rr]
    tl.table(Path(sys.argv[1]), rows)
    for row in rows:
        if row["n"] == 150:
            print(*[round(v, 3) if not isinstance(v, str) else v for v in row.values()])
    for c in [0.8, 0.7]:
        group = [r for r in rows if r["cap"] == c]
        print(
            c,
            {
                k: np.round([min(r[k] for r in group), max(r[k] for r in group)], 4)
                for k in ["v", "err", "est", "tail", "clips", "pre"]
            },
        )
