"""Reuse identical physics prefixes; no command retiming or future access."""

import sys
from pathlib import Path
from copy import deepcopy
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from fixed_cases import schedule, tl, ZERO
from scan_join import finish, plan
from handover import Handover
from test_handover import init


def cases(mode):
    if mode == "step":
        return [
            ("step", 0.9, -1.3, 150, g, 1, 150) for g in [1, 3, *range(6, 14), 20, 36]
        ]
    if mode == "seam":
        return [
            (sh, mu, -1.3, n, g, 1, n)
            for mu in (0.5, 0.7, 0.9)
            for sh, n in [("step", 150), ("smooth", 250)]
            for g in range(1, 46)
        ]
    if mode == "ramp":
        return plan("smooth_short") + [("smooth", 0.9, -1.3, 250, 39, 1, 250)]
    if mode == "long":
        return [
            ("step", 0.9, -1.3, 150, 36, 1, 150),
            ("smooth", 0.9, -1.3, 250, 39, 1, 250),
        ]
    if mode == "failure":
        return [
            k
            for stream in ["short", "smooth_short"]
            for k in plan(stream)
            if k[2] < 0
            and k[5] == 1
            and (
                (stream == "short" and 6 <= k[4] <= 13)
                or (stream == "smooth_short" and k[4] in [4, 6, *range(10, 17)])
            )
        ]
    if mode == "both":
        return plan("short") + plan("smooth_short")
    if mode == "focus":
        return cases("failure") + [
            ("step", 0.9, -1.3, 150, 36, 1, 150),
            ("smooth", 0.9, -1.3, 250, 39, 1, 250),
        ]
    return plan(mode)


def basis(keys):
    groups = defaultdict(set)
    for sh, mu, r, n, g, s, m in keys:
        groups[sh, mu, r, n].add(g)
    for k, gaps in groups.items():
        sh, mu, r, n = k
        start = schedule(sh, r, n, 0, 1, 150)[0]
        w = init("base", mu, start)
        i = 0
        for g in sorted(gaps):
            while i < g:
                w.step(ZERO)
                i += 1
            yield (*k, g), deepcopy(w)


def prepare(job):
    name, (sh, mu, r, n, g, s, m) = job
    w = deepcopy(WORLDS[sh, mu, r, n, g])
    c = Handover(name)
    for k, v in vars(w.controller).items():
        if k not in ("label", "features", "options_base"):
            setattr(c, k, v)
    w.controller = c
    before, after, stand = schedule(sh, r, n, g, s, m)
    data = dict(branch=name, shape=sh, mu=mu, w=r, n=n, pause=g, sign=s, m=m)
    return data, w, after, stand


def run(job):
    data, w, after, stand = prepare(job)
    return dict(**data, **finish(w, after, stand))


def show(rr):
    for k in dict.fromkeys((r["branch"], r["shape"]) for r in rr):
        a = [r for r in rr if (r["branch"], r["shape"]) == k]
        b = [r for r in a if r["stopped"] == 1]
        print(
            *k,
            len(a),
            "bad",
            len(a) - len(b),
            "clip",
            sum(r["clips"] > 0 for r in a),
            "touch",
            sum(r["wheel_limit"] > 0 for r in a),
            "err",
            [
                round(np.mean([abs(r["error"]) for r in b]), 3),
                round(max(abs(r["error"]) for r in b), 3),
            ]
            if b
            else "missing",
            flush=True,
        )


def simulate(path, mode, names, func=run, workers=13):
    global WORLDS
    assert not path.exists()
    keys = cases(mode)
    WORLDS = dict(basis(keys))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        data = list(ex.map(func, product(names, keys)))
    tl.table(path, data)
    show(data)


if __name__ == "__main__":
    simulate(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
