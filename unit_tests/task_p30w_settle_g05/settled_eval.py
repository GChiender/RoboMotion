"""Matched development cases and separate held-out combinations, no PPO assets."""

import sys
from settled_spin import paired as fresh
from time_band import run, ROOT, trial, problem
from same_plan import run as match, execute


def measured(c):
    return dict(
        fast_projections=c.fast_projections,
        fast_demand=c.fast_demand,
        fast_prediction=c.fast_prediction,
    )


def score(args):
    g, k = args
    cls, plan = fresh()
    d = trial(k, cls, plan)
    return dict(group=g, issue=int(problem(d)), **d, **measured(cls()))


def consecutive(k):
    cls, plan = fresh()
    r = dict(zip("style mu r n g m".split(), k, strict=True))
    try:
        r.update(execute(k, cls, plan))
    except (ValueError, AssertionError, KeyError) as e:
        r["status"] = repr(e)
    return dict(issue=int(problem(r)), **r, **measured(cls()))


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    workers = int(sys.argv[2])
    spin = [g for g in sys.argv[3:] if not g.startswith("same_")]
    if spin:
        run(out, spin, workers, score)
    else:
        out.mkdir(exist_ok=False, parents=True)
    for g in sys.argv[3:]:
        if g.startswith("same_"):
            match(out / (g + ".csv"), g[5:], consecutive, workers)
