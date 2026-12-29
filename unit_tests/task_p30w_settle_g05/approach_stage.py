"""Select only from the registered development stages. No G05 evaluation or optimizer."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from unittest.mock import patch
from functools import lru_cache

import approach_batch as ab
from review import ROOT, check
from joint_room import FIX, trial
from guard_review import detail
from approach_waypoint import prior, eligible, summary, sample, grid
from queue_series import check_chunks
from heading_repeat import verify_row

STAGES = ("screen", "development", "new", "extra", "fresh")
ALL = ("ramp", FIX)
original_card = ab.card_for


def choose(ref, variants):
    ok = [m for m, a in variants.items() if eligible(ref, a)]
    return (
        min(ok, key=lambda m: (variants[m]["worst"], variants[m]["relative"]))
        if ok
        else None
    )


@lru_cache(None)
def keys(stage):
    check(stage in STAGES, "not a development or expansion case")
    if stage == "screen":
        return sample()
    if stage == "development":
        return tuple(sorted(prior.reference()))
    if stage == "fresh":
        return grid()
    return tuple(prior.inputs(stage))


def same_if_inactive(base, row):
    active = int(row["projections_joint"])
    check(
        0 <= active <= int(row["requests_joint"])
        and (
            (active == 0 and int(row["initial_fix"]) == -1)
            or (active and int(row["initial_fix"]) >= 0)
        ),
        "joint event counter",
    )
    if not active:
        other = {k: row[k] for k in base if k != "version"}
        check(
            other == {k: v for k, v in base.items() if k != "version"},
            "inactive change",
        )


def room_card(name, phase, plan):
    d = original_card(name, phase, plan)
    for path in ("joint_room.py", "重启差速与共同轮速余量.md", "approach_stage.py"):
        d["sources"][path] = sha256((ROOT / path).read_bytes()).hexdigest()
    return d


def saved(name, phase):
    return check_chunks(ab.HERE / (name + "_" + phase), keys(phase), name)


def evaluate(name, stage, workers=None, resume=False):
    check(name in ALL, "invalid controller")
    fn, proof = (trial, room_card) if name == FIX else (ab.trial, ab.card_for)
    with patch.object(ab, "card_for", proof), patch.object(ab, "trial", fn):
        return ab.batch(name, stage, keys(stage), workers, resume)


def screen(workers=None, resume=False):
    ref = ab.study()
    updated = evaluate(FIX, "screen", workers, resume)
    a = saved("horizon", "screen")
    b = saved(FIX, "screen")
    for before, r in zip(a, b, strict=True):
        same_if_inactive(before, r)
    updated["changed"] = sum(int(r["projections_joint"]) > 0 for r in b)
    ref["variants"][FIX] = updated
    ref["candidates"] = [
        k for k, d in ref["variants"].items() if eligible(ref["frozen"], d)
    ]
    check(all(k in ALL for k in ref["candidates"]), "unexpected selection")
    return ref


def developed(workers=None, resume=False):
    prior_screen = screen()
    old = prior.reference()
    scope = summary(list(old.values()))
    result = {}
    for name in prior_screen["candidates"]:
        result[name] = evaluate(
            name, "development", workers if name == FIX else None, resume
        )
        new = detail(saved(name, "development"))
        for k, r in detail(saved(name, "screen")).items():
            verify_row(r, new[k])
    return dict(original=scope, variants=result, decision=choose(scope, result))


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("stage", choices=STAGES)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--workers", type=int, choices=range(1, 31))
    g.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    arg = p.parse_args()
    if arg.stage == "screen":
        result = screen(arg.workers, arg.resume)
    elif arg.stage == "development":
        result = developed(arg.workers, arg.resume)
    else:
        key = developed()["decision"]
        check(key is not None, "full development did not qualify")
        result = evaluate(key, arg.stage, arg.workers, arg.resume)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
