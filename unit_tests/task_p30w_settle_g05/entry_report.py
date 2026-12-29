"""Offline matched comparisons. Never pool screening rows into development results."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

import approach_stage as stage
from approach_batch import HERE, prior
from approach_review import trace_table
from audit import save, check_same
from entry_proof import failing
from guard_review import detail, ident
from motion_catalog import reference
from queue_plan import inputs, groups
from queue_totals import classify
from review import check


@lru_cache(None)
def identifiers():
    lookup = {}
    for tag in groups:
        for i, k in enumerate(inputs(tag)):
            lookup.setdefault(k, reference(tag, i))
    check(len(lookup) == 26366, "crossed catalog")
    return lookup


def pairs_for(tag, old, now):
    ids = identifiers()
    out = []
    for r in trace_table(old, now):
        k = ident(r)
        x = now[k]
        q = classify(x)
        y = old[k]
        check(tag in ("screen", "development", "new", "extra"), "unknown comparison")
        out.append(
            dict(
                scope=tag,
                case=ids[k],
                **r,
                reason=" ".join(failing(x)),
                old_fail=classify(y)["fail"],
                old_reason=" ".join(failing(y)),
                wz=q["peak"],
                heading=q["heading"],
                wheel_peak=q["wheel_max"],
                old_yaw_peak=classify(y)["yaw_peak"],
                old_wheel_peak=classify(y)["wheel_max"],
                approach_steps=int(x["approach_steps"]),
                joint_steps=int(x.get("projections_joint", 0)),
                first_fix=int(x.get("initial_fix", -1)),
                request_sha=x["request_sha"],
                mit=x["final_mit"],
                imu=x["packet_hash"],
            )
        )
    return out


def stats(items):
    n = len(items)
    check(
        n > 0
        and len({r["case"] for r in items}) == n
        and len({(r["scope"], r["version"]) for r in items}) == 1,
        "duplicate or pooled comparison",
    )

    def count(f):
        return int(sum(f(r) for r in items))

    increased = {}
    for field, previous in [
        ("after", "before"),
        ("all_peak", "all_peak_old"),
        *(
            (x, "old_" + x)
            for x in (
                "gap_turn",
                "relative_error",
                "late_error",
                "max_xy",
                "cycle_rl_20n",
            )
        ),
    ]:
        delta = np.array([abs(r[field]) - abs(r[previous]) for r in items])
        increased[field] = dict(
            improved=int(sum(delta < 0)),
            worse=int(sum(delta > 0)),
            same=int(sum(delta == 0)),
            mean=float(delta.mean()),
            worst=float(delta.max()),
            best=float(delta.min()),
        )
    return dict(
        count=n,
        both_pass=count(lambda r: not (r["old_fail"] or r["fail"])),
        regressed=count(lambda r: not r["old_fail"] and r["fail"]),
        improved_from_fail=count(lambda r: r["old_fail"] and not r["fail"]),
        both_fail=count(lambda r: r["old_fail"] and r["fail"]),
        differential_allocations=count(lambda r: r["joint_steps"] > 0),
        more_than_1=count(lambda r: r["after"] > 1),
        worst_deg=max(v["after"] for v in items),
        delta_abs=increased,
    )


def extreme_cases(items):
    check(bool(items), "empty")
    hits = defaultdict(list)
    for x in items:
        if x["fail"]:
            hits[x["case"]].append("rejected")
        if x["joint_steps"]:
            hits[x["case"]].append("joint")
    for f in (
        "first_error",
        "short_error",
        "error",
        "late_error",
        "gap_turn",
        "relative_error",
        "max_xy",
        "cycle_rl_20n",
        "all_peak",
        "wz",
        "heading",
        "wheel_peak",
        "delta_s",
    ):
        worst = max(items, key=lambda v: abs(v[f]))
        hits[worst["case"]].append(f)
    return {k: " ".join(v) for k, v in sorted(hits.items())}


def variants(tag, meta):
    check(tag in ("screen", "development") and meta is not None, "unavailable scope")
    return tuple(meta["variants"])


def build(tag):
    result = stage.screen() if tag == "screen" else stage.developed()
    base = prior.reference()
    ref = {k: base[k] for k in stage.keys(tag)}
    pairs = []
    replays = []
    groups = []
    summary = {}
    for name in variants(tag, result):
        now = detail(stage.saved(name, tag))
        matched = pairs_for(tag, ref, now)
        a = stats(matched)
        summary[name] = a
        q = result["variants"][name]
        check(
            a["regressed"] + a["both_fail"] == q["fails"]
            and a["worst_deg"] == q["worst"]
            and sum(r["pass1"] for r in matched) == q["pass1"],
            "summary mismatch",
        )
        picks = extreme_cases(matched)
        for k, v in picks.items():
            replays.append(dict(scope=tag, version=name, case=k, reason=v))
        pairs.extend(matched)
        for f in ("label", "mu", "r", "sign", "g"):
            for value in sorted(set(r[f] for r in matched)):
                z = [r for r in matched if r[f] == value]
                a = stats(z)
                groups.append(
                    dict(
                        scope=tag,
                        version=name,
                        field=f,
                        value=value,
                        count=len(z),
                        fail=sum(v["fail"] for v in z),
                        **{
                            key: float(np.mean([abs(v[key]) for v in z]))
                            for key in (
                                "gap_turn",
                                "old_gap_turn",
                                "relative_error",
                                "old_relative_error",
                                "late_error",
                                "old_late_error",
                            )
                        },
                        **{
                            key + "_max": max(abs(v[key]) for v in z)
                            for key in (
                                "after",
                                "max_xy",
                                "wz",
                                "heading",
                                "cycle_rl_20n",
                                "wheel_peak",
                                "all_peak",
                            )
                        },
                    )
                )
    tables = dict(comparison=pairs, by_condition=groups, replay_plan=replays)
    for table, f in [("failures", "fail"), ("reservations", "joint_steps")]:
        subset = [v for v in pairs if v[f]]
        if subset:
            tables[table] = subset
    return dict(
        scope=tag,
        decision_inputs=result,
        paired=summary,
        hardware=False,
        training=False,
        holdout_read=False,
    ), tables


def proof(tag, write=False):
    scope = HERE / ("review_" + tag)
    report, tables = build(tag)
    if write:
        save(scope, report, tables)
    else:
        with TemporaryDirectory() as tmp:
            temp = Path(tmp) / "review"
            save(temp, report, tables)
            check_same(scope, temp)
    return dict(
        scope=tag,
        paired=len(tables["comparison"]),
        selected=len(tables["replay_plan"]),
        failures=len(tables.get("failures", [])),
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("scope", choices=("screen", "development"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    opt = p.parse_args()
    print(json.dumps(proof(opt.scope, opt.write)))
