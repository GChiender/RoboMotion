"""Queue stress against the same virtual P30W. Frozen targets and timing, no optimization."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from review import BASE, rows, check, close, finite, fingerprint
from net_review import sections
from heading_repeat import choose, identity as named, verify_row
from fine_conditions import CONDITIONS, apply, verify_imu
from full_imu import CHECKS, grids, tl

EXTRA = ("label", "clearance_m", "hit")


def inputs():
    all_rows = rows(BASE / "results/heading_episodes.csv")
    dev = [r for r in all_rows if r["scope"] != "new"]
    new = [r for r in all_rows if r["scope"] == "new"]
    check(
        len(new) == 640
        and len(dev) == 10079
        and set(map(named, new)) == set(grids("new")),
        "independent input grid",
    )
    focus = set(choose(dev)) | set(CHECKS)
    groups = dict(
        focus={named(r): r for r in dev if named(r) in focus},
        new={named(r): r for r in new},
    )
    check(
        set(groups["focus"]) == focus and not focus.intersection(groups["new"]),
        "incomplete focus cases",
    )
    return {
        g: {k: {f: a for f, a in r.items() if f != "scope"} for k, r in group.items()}
        for g, group in groups.items()
    }


def reasons(r):
    good, _ = sections([r])
    if good:
        verify_imu(r)
        return []
    if r["status"] != "released":
        return ["abort"]
    problems = []
    for keys, limit in (
        ("first_error short_error error", 2.0),
        ("cycle_wz cycle_psi_dot", 1.30),
        ("clips pre wheel cycle_over_ms cycle_psi_ms", 0),
    ):
        for name, v in zip(keys.split(), finite(r, keys), strict=True):
            if abs(v) > limit:
                problems.append(name)
    for name, expected in [("zero_ticks", 200), ("quiet500", 1), ("short_quiet", 1)]:
        if int(r[name]) != expected:
            problems.append(name)
    check(problems, "unexplained failure")
    return problems


def check_matrix(data, all_rows):
    expected = set(product(CONDITIONS, data))
    found = {(r["label"], named(r)): r for r in all_rows}
    check(
        len(all_rows) == len(expected) and set(found) == expected,
        "incomplete driver matrix",
    )
    for (label, k), r in found.items():
        a = data[k]
        if label == "nominal":
            verify_row(a, {f: x for f, x in r.items() if f not in EXTRA})
        reasons(r)
        if r["status"] == "released":
            check(
                all(a[f] == r[f] for f in ("first_goal", "last_goal", "target_deg")),
                "changed area",
            )
            for col in ("mit_hash", "prior_sha", "request_sha", "packet_hash"):
                fingerprint(r[col])
            check(r["hit"] == r["clearance_m"] == "", "unexpected layout")
            close(
                float(r["error"]),
                float(r["first_error"])
                + float(r["gap_turn"])
                + float(r["relative_error"]),
                "heading decomposition",
            )
    return found


def plan(group):
    return list(product(CONDITIONS[1:], sorted(group)))


def run(dest, workers):
    groups = inputs()
    dest.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for label, group in groups.items():
            items = plan(group)
            for start in range(0, len(items), 240):
                a = list(pool.map(apply, items[start : start + 240]))
                tl.table(
                    dest / f"{label}_{start:04d}.csv", sorted(a, key=lambda v: -len(v))
                )
                print(
                    label,
                    start,
                    len(a),
                    sum(v["failed"] for v in a),
                    *(
                        round(max((abs(v[f]) for v in a if f in v), default=-1), 6)
                        for f in ["error", "cycle_wz", "cycle_psi_dot"]
                    ),
                    flush=True,
                )


def assess(folder):
    checked = {}
    focus = {
        (r["label"], named(r)): r for r in rows(BASE / "fine_conditions/driver.csv")
    }
    failed = []
    summary = []
    for tag, data in inputs().items():
        a = [dict(label="nominal", **r, hit="", clearance_m="") for r in data.values()]
        for file in sorted(folder.glob(tag + "_*.csv")):
            a.extend(rows(file))
        matrix = check_matrix(data, a)
        if tag == "focus":
            for k, old in focus.items():
                verify_row(old, matrix[k])
        for label in (*CONDITIONS, "all"):
            members = [r for (g, _), r in matrix.items() if label in (g, "all")]
            complete = [v for v in members if v["status"] == "released"]
            defects = [reasons(v) for v in members]
            if label == "all":
                for r, p in zip(members, defects, strict=True):
                    if p:
                        failed.append(dict(group=tag, issues=" ".join(p), **r))
            changes = [
                abs(float(v["error"]) - float(data[named(v)]["error"]))
                for v in complete
            ]
            summary.append(
                dict(
                    group=tag,
                    queue=label,
                    inputs=len(data),
                    count=len(members),
                    complete=len(complete),
                    failed=sum(bool(p) for p in defects),
                    affected_inputs=len(
                        {named(v) for v, p in zip(members, defects, strict=True) if p}
                    ),
                    mean_abs=sum(abs(float(v["error"])) for v in complete)
                    / len(complete),
                    above_one=sum(abs(float(v["error"])) > 1.0 for v in complete),
                    largest_move=max(changes),
                    **{
                        f: max(abs(float(v[f])) for v in complete)
                        for f in "first_error short_error error cycle_wz cycle_psi_dot cycle_rl_n cycle_rl_20n max_xy final_peak".split()
                    },
                )
            )
        checked[tag] = dict(
            summary[-1], issues=dict(Counter(x for d in defects for x in d))
        )
    return checked, summary, failed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--run", type=int)
    p.add_argument("--write", type=Path)
    arg = p.parse_args()
    if arg.run:
        run(arg.dest, arg.run)
    status, table, fail = assess(arg.dest)
    print(json.dumps(status, ensure_ascii=False))
    if arg.write:
        arg.write.mkdir(exist_ok=False)
        tl.dump(arg.write / "status.json", status)
        tl.table(arg.write / "queues.csv", table)
        if fail:
            tl.table(arg.write / "failed.csv", sorted(fail, key=lambda r: -len(r)))
