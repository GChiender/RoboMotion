"""Evaluate two predeclared approaches with the original delay and three-window checks."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from measure import tl
from review import BASE, ROOT, check, rows
from guard_review import ident
from queue_series import start, check_chunks, blocks
from queue_plan import card
from stand_batch import validate
from approach_waypoint import (
    MODES,
    trial,
    summary,
    eligible,
    sample,
    grid,
    prior,
    fading,
)

HERE = BASE / "entry"


def card_for(name, phase, keys):
    files = (
        *fading.FILES,
        "approach_waypoint.py",
        "return_damping.py",
        "approach_batch.py",
        "经过点减速复核计划.md",
        "queue_totals.py",
        "full_imu.py",
        "settle.py",
        "angle_control.py",
    )
    version = card("focus", name, files)["sources"]
    return dict(
        name=name,
        phase=phase,
        count=len(keys),
        sources=version,
        inputs=sha256(repr(tuple(keys)).encode()).hexdigest(),
    )


def work(job):
    return trial(job)[1]


def batch(mode, phase, keys, workers=0, resume=False):
    root = HERE / (mode + "_" + phase)
    spec = card_for(mode, phase, keys)
    start(root, spec, resume or not workers)
    if workers:
        with ProcessPoolExecutor(workers) as pool:
            for f, part in blocks(keys):
                dest = root / f
                if not dest.is_file():
                    d = list(pool.map(work, ((mode, k) for k in part)))
                    temp = dest.with_suffix(".part")
                    tl.table(temp, d)
                    validate(rows(temp), part, mode)
                    check(not dest.exists(), "already present")
                    temp.rename(dest)
                a = rows(dest)
                print(
                    mode,
                    phase,
                    f,
                    len(a),
                    sum(int(v["extended_failed"]) for v in a),
                    flush=True,
                )
    data = check_chunks(root, keys, mode)
    check([ident(r) for r in data] == list(keys), "reordered inputs")
    return summary(data)


def study(workers=0, resume=False):
    k = sample()
    old = prior.reference()
    ref = summary([old[i] for i in k])
    variants = {m: batch(m, "screen", k, workers, resume) for m in MODES}
    valid = [m for m, d in variants.items() if eligible(ref, d)]
    decision = (
        min(valid, key=lambda m: (variants[m]["worst"], variants[m]["relative"]))
        if valid
        else None
    )
    return dict(frozen=ref, variants=variants, decision=decision, reserved=len(grid()))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--workers", type=int, choices=range(1, 31))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    print(json.dumps(study(args.workers, args.resume), allow_nan=False))
