"""Rerun and independently audit all selected failures and extrema with matched baselines."""

from argparse import ArgumentParser
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from approach_batch import HERE, prior
from approach_stage import saved, keys
from entry_report import identifiers, extreme_cases
from entry_proof import VERSIONS, rerun, review
from measure import tl
from review import check, rows, load_trace
from guard_review import detail
from heading_repeat import verify_row
from experiment_audit import compare_saved


@lru_cache(None)
def lookup():
    return {v: k for k, v in identifiers().items()}


def requested(tag, plan):
    check(tag in ("screen", "development") and plan, "invalid plan")
    targets = set()
    cases = set()
    allowed = set(keys(tag))
    for r in plan:
        name, code = r["version"], r["case"]
        check(
            r["scope"] == tag
            and name in VERSIONS
            and lookup().get(code) in allowed
            and (name, code) not in targets,
            "unregistered witness",
        )
        targets.add((name, code))
        cases.add(code)
    return [("fading", c) for c in sorted(cases)] + sorted(targets)


def merge(code, name, item):
    check(item["sender"] == name, "changed control")
    return dict(case=code, **item)


def directory(tag):
    return HERE / ("witness_" + tag)


def selected(tag):
    tab = HERE / ("review_" + tag)
    plan = rows(tab / "replay_plan.csv")
    pairs = rows(tab / "comparison.csv")
    check(
        set(p["version"] for p in plan) == set(r["version"] for r in pairs),
        "missing candidate",
    )
    for m in sorted({p["version"] for p in plan}):
        events = [
            {
                k: v
                if k
                in (
                    "case",
                    "version",
                    "scope",
                    "label",
                    "reason",
                    "old_reason",
                    "request_sha",
                    "mit",
                    "imu",
                    "r",
                    "mu",
                )
                else float(v)
                for k, v in r.items()
            }
            for r in pairs
            if r["version"] == m
        ]
        check(
            extreme_cases(events)
            == {v["case"]: v["reason"] for v in plan if v["version"] == m},
            "witness selection",
        )
    return requested(tag, plan)


@lru_cache(None)
def reference(tag, name):
    return prior.reference() if name == "fading" else detail(saved(name, tag))


def save_motion(job):
    dst, name, code, record = job
    k = lookup()[code]
    path = dst / (name + "_" + code + ".npz")
    if not path.exists():
        d, a = rerun(name, k)
        verify_row(record, a)
        review(d, record)
        tmp = path.with_suffix(".part")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **d)
        review(load_trace(tmp), record)
        check(not path.exists(), "duplicate proof")
        tmp.rename(path)
    return path.name


def audit(tag, workers=None, resume=False):
    plan = selected(tag)
    dst = directory(tag)
    to_run = [(dst, m, c, reference(tag, m)[lookup()[c]]) for m, c in plan]
    if workers:
        dst.mkdir(exist_ok=resume)
        with ProcessPoolExecutor(workers) as pool:
            for i, v in enumerate(pool.map(save_motion, to_run), 1):
                if i % 10 == 0:
                    print("verified", i, "of", len(plan), flush=True)
    check(
        {p.name for p in dst.glob("*.npz")} == {m + "_" + c + ".npz" for m, c in plan}
        and not list(dst.glob("*.part")),
        "different traces",
    )
    a = []
    for _, m, c, record in to_run:
        d = load_trace(dst / (m + "_" + c + ".npz"))
        a.append(merge(c, m, review(d, record)))
    output = dst / "observations.csv"
    if workers and not output.exists():
        tl.table(output, a)
    compare_saved(output, a)
    return dict(
        scope=tag,
        repeated=len(a),
        substeps=sum(r["substeps"] for r in a),
        legacy=sum(r["sender"] == "fading" for r in a),
        failures=sum(r["fail"] for r in a),
        wheel_events=sum(r["wheel"] for r in a),
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("stage", choices=("screen", "development"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--workers", type=int, choices=range(1, 31))
    p.add_argument("--resume", action="store_true")
    opt = p.parse_args()
    print(json.dumps(audit(opt.stage, opt.workers, opt.resume)))
