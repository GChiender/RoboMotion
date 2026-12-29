"""Cross-check selected analytic startup laws on the old edge cases."""

from copy import deepcopy
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys
from fixed_cases import cd, World, schedule, ZERO, tl
from scan_join import plan, finish

if __package__:
    from .lift import Lift
else:
    from lift import Lift


def run(job):
    name, shape, mu, rate, n, sign, m, gaps = job
    before, _, _ = schedule(shape, rate, n, 0, sign, m)
    w = cd.physical(World(controller=Lift(name)), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    for v in before:
        w.step((0.0, 0.0, v))
    now = 0
    out = []
    for gap in gaps:
        while now < gap:
            w.step(ZERO)
            now += 1
        _, after, stand = schedule(shape, rate, n, gap, sign, m)
        r = finish(deepcopy(w), after, stand)
        out.append(
            dict(
                name=name, shape=shape, mu=mu, w=rate, n=n, sign=sign, m=m, gap=gap, **r
            )
        )
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    assert not out.exists()
    cases = {}
    for mode in ("edges", "neighbors"):
        for sh, mu, w, n, t, s, m in plan(mode):
            if sh != "cosine" and abs(w) == 1.3 and s * w < 0:
                cases.setdefault((sh, mu, w, n, s, m), set()).add(t)
    names = sys.argv[2:]
    tasks = [
        (name, *k, sorted(g))
        for name in names
        for k, g in cases.items()
        if "linear" not in name or k[0] == "step"
    ]
    with ProcessPoolExecutor(max_workers=5) as ex:
        data = [
            v for a in ex.map(run, sorted(tasks, key=lambda t: -len(t[-1]))) for v in a
        ]
    tl.table(out, data)
    for name, mu, sh in product(names, (0.7, 0.9), ("step", "smooth")):
        a = [
            r for r in data if r["name"] == name and r["mu"] == mu and r["shape"] == sh
        ]
        if not a:
            continue
        complete = [r for r in a if r["stopped"] == 1]
        print(
            name,
            mu,
            sh,
            len(a),
            len(complete),
            sum(v["clips"] > 0 for v in a),
            sum(v["wheel_limit"] > 0 for v in a),
            sum(v["pre"] > 0 for v in a),
            round(max(abs(v["error"]) for v in complete), 3),
        )
