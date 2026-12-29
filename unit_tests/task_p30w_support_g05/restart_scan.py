"""Re-evaluate fixed restart schedules. Preserve physical state and command queues."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import numpy as np
from support_runs import tl, World, Candidate, CONFIG, ZERO, yaw, cd
import pauses
from restart_map import shaped


def tail(w, seq, stand):
    origin = w.data.qpos[:2].copy()
    y = []
    tilt = [w.down[2]]
    limit = 0
    xy = 0.0
    status = "complete"
    for i, v in enumerate(seq):
        y.append(yaw(w.data))
        try:
            u = w.step((0.0, 0.0, v), "stand" if stand and i >= 150 else "walk")
        except ValueError as exc:
            status = str(exc)
            break
        limit += int((abs(u[12:, 1]) >= 15).sum())
        tilt.append(w.down[2])
        xy = max(xy, np.linalg.norm(w.data.qpos[:2] - origin))
    v, r = map(np.linalg.norm, np.split(w.data.qvel[:6], 2))
    ok = status == "complete"
    dy = np.degrees(np.unwrap(y) - y[0])
    return dict(
        outcome=status,
        second_deg=np.median(dy[-25:]) if ok else None,
        clips=w.saturation.sum(),
        wheel_limit=limit,
        peak_xy_m=xy,
        tilt_deg=np.degrees(np.arccos(np.clip(-max(tilt), -1.0, 1.0))),
        end_speed=v if ok else None,
        end_rate=r if ok else None,
        stopped=int(v < 0.03 and r < 0.06) if ok else None,
    )


def run(job):
    name, shape, rate, n, mu, scope = job
    w = cd.physical(World(controller=Candidate(**CONFIG[name])), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    smooth = shape == "smooth"
    if smooth:
        cmd, j, _ = shaped(rate, 1, n, 150, 0)
        seq = cmd[:j]
    else:
        steps = pauses.motion(rate, shape)
        seq = [s[2][2] for s in steps[:75] + [steps[75]] * (n - 150) + steps[75:]]
    for u in seq:
        w.step((0.0, 0.0, u))
    if scope == "full":
        gaps = (*range(63, 108), 125, 150) if n == 150 else range(74, 101)
    elif scope == "boundary":
        gaps = (73, 74, 75, 76) if smooth else (74, 75)
    else:
        gaps = ()
    rows = []
    branches = [deepcopy(w)] if scope == "edge" else []
    for gap in range(1, max(gaps or (110,)) + 1):
        prior = w.controller.direction
        w.step(ZERO)
        if scope == "edge":
            branches.append(deepcopy(w))
            if prior and not w.controller.direction:
                snapshots = [(gap - 1, branches[-2]), (gap, branches[-1])]
                break
            branches = branches[-1:]
        elif gap in gaps:
            branches.append((gap, deepcopy(w)))
    if scope != "edge":
        snapshots = branches
    else:
        tl.need(len(branches) == 2, "no observed transition")
    for gap, branch in snapshots:
        for sign, m in product((-1, 1), (150, 250) if smooth else (150,)):
            if smooth:
                cmd, j, _ = shaped(rate, sign, n, m, gap)
                np.testing.assert_array_equal(cmd[:j], np.r_[seq, np.zeros(gap)])
                second = cmd[j:]
            else:
                second = [x[2][2] for x in pauses.motion(rate * sign, shape)] + [
                    0.0
                ] * 75
            c = branch.controller
            rows.append(
                dict(
                    branch=name,
                    shape=shape,
                    w=rate,
                    sign=sign,
                    n=n,
                    m=m,
                    mu=mu,
                    pause=gap,
                    quiet=c.quiet_frames,
                    held=c.direction,
                    **tail(deepcopy(branch), second, not smooth),
                )
            )
    return rows


def main(out, scope, names):
    jobs = []
    for name in names:
        if scope in ("full", "boundary"):
            jobs.extend(
                product(
                    (name,), ("step",), (-1.3, 1.3), range(151, 174), (0.7,), (scope,)
                )
            )
        if scope == "full":
            jobs.extend(
                product(
                    (name,), ("step", "cosine"), pauses.RATES, (150,), (0.7,), (scope,)
                )
            )
        if scope == "boundary":
            jobs.extend(
                product((name,), ("smooth",), pauses.RATES, (250,), (0.7,), (scope,))
            )
        if scope == "edge":
            for shape, n in (("step", 150), ("smooth", 250), ("cosine", 150)):
                jobs.extend(
                    product((name,), (shape,), pauses.RATES, (n,), (0.7, 0.9), (scope,))
                )
    with ProcessPoolExecutor(max_workers=14) as pool:
        rows = [r for group in pool.map(run, jobs) for r in group]
    tl.table(out, rows)
    print(out, len(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
