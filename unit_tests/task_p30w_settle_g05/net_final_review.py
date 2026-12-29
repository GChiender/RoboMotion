"""Compare route candidates and counterexamples without folding one into the other."""

from collections import Counter
import sys
import numpy as np
from review import ROOT, BASE, key, select, check, rows, close, load_trace, finite
from net_review import (
    ID,
    EXAMPLES,
    coherent,
    sections,
    waypoint_set,
    motion_pairs,
    trace,
    summarize,
)
from net_candidate import develop
from route_probe import CASES, check_end
from route_conditions import verify as environments


def first():
    old = rows(BASE / "net_pilot/pilot_0000.csv")
    select(old, ID, develop("pilot"))
    ok, bad = sections(old)
    check(len(ok) == 71 and len(bad) == 1 and int(bad[0]["clips"]) == 2, "first clip")
    example = load_trace(BASE / "net_pilot" / ("_".join(key(bad[0], ID)) + ".npz"))
    check(example["clips"][372, 5] == 2 and example["clips"].sum() == 2, "wrong joint")
    return len(bad)


def read(folder, label, allow_failure=False):
    data = [r for f in sorted(folder.glob(label + "_*.csv")) for r in rows(f)]
    block = select(data, ID, develop(label))
    valid, failures = sections(data)
    check(
        allow_failure or not failures,
        ("failed cases", folder.name, label, len(failures)),
    )
    for r in valid:
        coherent(r)
    return block


def join(cases, other):
    n = 0
    for k, r in other.items():
        if k in cases:
            check(cases[k] == r, "nonrepeatable route")
            n += 1
        else:
            cases[k] = r
    return n


def contrast(old, full):
    check(old.keys() == full.keys(), "paired data missing")
    pairs = []
    for k, a in old.items():
        b = full[k]
        check(k == key(a, ID) == key(b, ID) and b["failed"] == "0", "wrong route")
        q = dict(zip(ID.split(), k, strict=True))
        visible = a["status"] == "released"
        if visible:
            for name in (
                "first_error",
                "first_s",
                "first_goal",
                "last_goal",
                "gap_turn",
                "restart_yaw",
                "integrated_deg",
                "target_deg",
                "internal_goal",
                "prior_sha",
            ):
                check(a[name] == b[name], ("different onset or target", k, name))
            n = (float(a["active_s"]) - float(b["active_s"])) / 0.02
            check(abs(n - round(n)) < 1.0e-9 and n >= 0.0, "not a terminal-only change")
            if n == 0:
                check(a == b, "changed output without early switch")
        z = dict(
            **q,
            **{
                ("before_" + name): a.get(name, "")
                for name in (
                    "status",
                    "failed",
                    "active_s",
                    "error",
                    "short_error",
                    "max_xy",
                    "clips",
                    "cycle_wz",
                )
            },
            **{
                ("after_" + name): b[name]
                for name in (
                    "status",
                    "failed",
                    "active_s",
                    "error",
                    "short_error",
                    "max_xy",
                    "clips",
                    "cycle_wz",
                )
            },
            ticks_earlier=int(round(n)) if visible else "",
        )
        pairs.append(z)
    ok = [r for r in pairs if r["ticks_earlier"] != ""]
    result = dict(
        attempts=len(old),
        failed=sum(int(r["before_failed"]) for r in pairs),
        scored=len(ok),
        later=sum(r["ticks_earlier"] < 0 for r in ok),
        earlier=sum(r["ticks_earlier"] > 0 for r in ok),
        largest_cut=max(r["ticks_earlier"] for r in ok),
        peak_end=max(abs(float(r["before_error"])) for r in ok),
        max_short=max(abs(float(r["before_short_error"])) for r in ok),
    )
    return result, pairs


def allticks(folder=BASE / "stop_trace"):
    steps = 0
    items = []
    limiting = 0
    for k in CASES:
        d = load_trace(folder / ("_".join(map(str, k)) + ".npz"))
        j, p, a = (int(d[n]) for n in ("start", "off", "waypoint"))
        check(
            j - a == k[4]
            and not d["request"][a:j].any()
            and not d["reference"][a:j].any(),
            "gap",
        )
        check(len(d["request"]) == p + 500, "tail")
        check(not d["clips"].any(), "clip in trace")
        steps += len(d["body"])
        items.append(
            int(
                np.count_nonzero(d["request"][p:])
                + np.count_nonzero(d["reference"][p:])
            )
        )
        limiting += np.count_nonzero(abs(d["mit"][:, 12:, 1]) >= 15.0)
    check(not any(items) and not limiting, "scheduled turn after release or limit")
    return dict(count=len(items), movement_after_zero=sum(items), steps=steps)


def single_set(folder, labels, allow):
    register = {}
    summary = {}
    for name in labels:
        part = read(folder, name, allow)
        repeated = join(register, part)
        good, bad = sections(list(part.values()))
        summary[name] = dict(
            count=len(part), failed=len(bad), overlap=repeated, valid=summarize(good)
        )
    return register, summary


def pair_stats(matched):
    result = {}
    for metric in (
        "net_error",
        "max_xy",
        "wz",
        "heading",
        "active_s",
        "rl_n",
        "rl20_n",
    ):
        v, w = [
            abs(np.array([float(r[tag + "_" + metric]) for r in matched]))
            for tag in ("prior", "current")
        ]
        result[metric] = dict(
            matches=len(matched),
            old_max=v.max(),
            new_max=w.max(),
            old_mean=v.mean(),
            new_mean=w.mean(),
            improved=int((v - w > 1.0e-7).sum()),
            increased=int((w - v > 1.0e-7).sum()),
            old_above_2=int((v > 2).sum()) if metric == "net_error" else None,
            new_above_2=int((w > 2).sum()) if metric == "net_error" else None,
        )
    return result


def original_cases(folder):
    data = select(rows(folder / "examples.csv"), ID, EXAMPLES)
    for k, r in data.items():
        trace(r, load_trace(folder / ("_".join(k) + ".npz")))
    return data


def variants(reg):
    original = {}
    half = {}
    summaries = {}
    table = []
    baseline, _ = single_set(BASE / "net", ("pilot", "reverse", "same"), True)
    adj = rows(ROOT / "net_adjacent/results.csv")
    for rule in ("Approach", "Stop"):
        a = select(
            [
                {n: v for n, v in r.items() if n != "rule"}
                for r in adj
                if r["rule"] == rule
            ],
            ID,
            develop("side"),
        )
        if rule == "Approach":
            join(baseline, a)
        else:
            check(all(reg[k] == r for k, r in a.items()), "changed adjacent run")
    half, _ = single_set(BASE / "ticks", ("pilot", "reverse", "same", "side"), True)
    check(len(half) == len(baseline) == 8668, "development count")
    for name, data in [("approach", baseline), ("half", half)]:
        summaries[name], pairs = contrast(data, {k: reg[k] for k in data})
        summaries[name]["counterexamples"] = [
            key(r, ID) for r in data.values() if r["failed"] == "1"
        ]
        table.extend(dict(variant=name, **r) for r in pairs)
    examples = original_cases(BASE / "net_examples")
    check(
        all(baseline[k] == r for k, r in examples.items()), "changed earlier snapshots"
    )
    summaries["initial_pilot_failed"] = first()
    return summaries, table


def detail(data):
    p = summarize(list(data.values()))
    p["signs"] = {
        str(k): summarize([x for x in data.values() if int(x["sign"]) == k])
        for k in (-1, 1)
    }
    p["mean_error_by_mu"] = {}
    for mu in sorted(set(r["mu"] for r in data.values())):
        a = [r for r in data.values() if r["mu"] == mu]
        p["mean_error_by_mu"][mu] = dict(
            count=len(a),
            mae_deg=np.mean([abs(float(x["error"])) for x in a]),
            max_abs_deg=max(abs(float(x["error"])) for x in a),
            p95_deg=np.quantile([abs(float(x["error"])) for x in a], 0.95),
        )
    p["above_tight_one_deg"] = sum(abs(float(r["error"])) > 1.0 for r in data.values())
    p["p95_deg"] = np.quantile([abs(float(x["error"])) for x in data.values()], 0.95)
    p["max_wheel_actual_target"] = max(float(r["final_peak"]) for r in data.values())
    p["peak_pre"] = max(float(r["pre_peak"]) for r in data.values())
    p["max_total_zero_drift"] = max(
        abs(float(r["release_deg"]) - float(r["final_deg"])) for r in data.values()
    )
    return p


def report(new=True):
    out = {}
    current, sets = single_set(
        BASE / "stop", ("pilot", "reverse", "same", "side"), False
    )
    check(len(current) == 8668, "current development count")
    out["original_relative"], old = waypoint_set()
    out["development"] = detail(current)
    out["cohorts"] = sets
    out["variants"], table = variants(current)
    out["end_check"] = check_end(BASE / "stop_trace", current, old)
    out["terminal"] = allticks()
    out["environment"] = environments(BASE / "stop_conditions", current)
    if new:
        more = read(BASE / "stop_new", "new")
        check(join(current, more) == 0 and len(current) == 9308, "fresh test isolation")
        out["new"] = detail(more)
    out["unique"] = detail(current)
    paired = motion_pairs(old, current)
    out["paired"] = pair_stats(paired)
    check(
        len(paired) == 7176 and out["paired"]["net_error"]["old_above_2"] == 6670,
        "wrong comparison",
    )
    check(out["paired"]["net_error"]["new_above_2"] == 0, "excess heading")
    return out, dict(
        heading_pairs=paired,
        heading_episodes=list(current.values()),
        terminal_comparison=table,
    )


if __name__ == "__main__":
    result, records = report(len(sys.argv) == 1)
    print(result["variants"])
    print(result["paired"])
    print({n: len(d) for n, d in records.items()})
