"""Fresh prefix per command group. Every branch shares only physical history."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from transition import Transition
from fixed_cases import ZERO, schedule, cd, World, tl
from scan_join import finish
from trials import cases


def warm(mu, seq, cls=Transition):
    w = cd.physical(World(controller=cls()), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    for z in seq:
        w.step((0.0, 0.0, z))
    return w


def batch(job):
    (sh, mu, rate, n), tail, cls, label = job
    start = schedule(sh, rate, n, 0, 1, 150)[0]
    w = warm(mu, start, cls)
    i = 0
    data = []
    for g, s, m in tail:
        while i < g:
            w.step(ZERO)
            i += 1
        a, b, c = schedule(sh, rate, n, g, s, m)
        assert len(a) == len(start) + g and not any(a[len(start) :])
        data.append(
            dict(
                branch=label,
                shape=sh,
                mu=mu,
                w=rate,
                n=n,
                pause=g,
                sign=s,
                m=m,
                **finish(deepcopy(w), b, c),
            )
        )
    return data


def grid(out, mode, cls=Transition, label="transition"):
    assert not out.exists()
    groups = defaultdict(list)
    for sh, mu, r, n, g, s, m in cases(mode):
        groups[sh, mu, r, n].append((g, s, m))
    jobs = []
    for key, rr in groups.items():
        a = sorted(rr)
        for i in range(0, len(a), 16):
            jobs.append((key, a[i : i + 16], cls, label))
    with ProcessPoolExecutor(max_workers=15) as ex:
        result = [
            v
            for part in ex.map(batch, sorted(jobs, key=lambda u: -len(u[1])))
            for v in part
        ]
    tl.table(out, result)
    print(
        mode,
        len(result),
        "unstopped",
        sum(v["stopped"] != 1 for v in result),
        "clipped",
        sum(v["clips"] > 0 for v in result),
        "touch",
        sum(v["wheel_limit"] > 0 for v in result),
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[2:]:
        grid(Path(sys.argv[1]) / (name + ".csv"), name)
