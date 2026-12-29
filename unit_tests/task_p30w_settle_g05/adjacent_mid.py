"""Audit G05 development history pairs separately from the long-turn gap sweep."""

import argparse
from statistics import median, fmean
import json
import numpy as np
from mid_times import DEST, CONDITIONS
from mid_map import SURFACES, HISTORY
from mid_time_review import verify_keys
from review import load_trace, check, rows, close
from measure import tl
from experiment_audit import compare_saved


def source():
    return rows(DEST / "profiles.csv")


def identifier(r):
    return (r["label"], float(r["mu"]), float(r["rate"]), int(r["phase"]), r["history"])


def partners(a):
    verify_keys([(r["label"], int(r["case"]), float(r["mu"])) for r in a])
    index = {}
    for r in a:
        g = int(r["gap"])
        check((r["history"], g) in HISTORY, "history")
        k = identifier(r)
        if not g:
            continue
        s = index.setdefault(k, {})
        check(g not in s, "duplicate partner")
        s[g] = r
    check(
        len(index) == 1920 and all(set(q) == {74, 75} for q in index.values()),
        "pair grid",
    )
    return [(index[t][74], index[t][75]) for t in sorted(index)]


def inspect(a, b):
    check(
        (int(a["gap"]), int(b["gap"])) == (74, 75)
        and identifier(a) == identifier(b)
        and a["n"] == b["n"],
        "incompatible pair",
    )
    label, mu, rate, phase, history = identifier(a)
    i, j = int(a["case"]), int(b["case"])
    q = []
    for r in (a, b):
        z = load_trace(DEST / f"{label}_{int(r['case']):03d}_{mu}.npz")
        check(
            r["physical_sha"] == str(z["physical_sha"])
            and z["clocks"].shape == (94, 6),
            "identity",
        )
        q.append(z)
    check(
        np.array_equal(q[0]["accepted"], q[1]["accepted"]) and a["goal"] == b["goal"],
        "different request",
    )
    clocks = float(abs(q[1]["clocks"] - q[0]["clocks"]).max())
    d = {
        "d_" + k: float(b[k]) - float(a[k])
        for k in (
            "error",
            "at_zero",
            "at100",
            "first100",
            "later",
            "body_wz0",
            "body_wz_zero",
        )
    }
    close(
        [d["d_at_zero"] + d["d_first100"], d["d_at100"] + d["d_later"]],
        [d["d_at100"], d["d_error"]],
        "decomposition mismatch",
    )
    return dict(
        case74=i,
        case75=j,
        label=label,
        mu=mu,
        rate=rate,
        n=int(a["n"]),
        history=history,
        phase=phase,
        clock_delta=clocks,
        **d,
        later_larger=int(abs(d["d_later"]) > abs(d["d_at100"])),
    )


def counts(d):
    v = [abs(r["d_error"]) for r in d]
    return dict(
        n=len(d),
        max_0=max(abs(r["d_at_zero"]) for r in d),
        max_100=max(abs(r["d_at100"]) for r in d),
        max_end=max(v),
        mean_end=fmean(v),
        median_end=median(v),
        gt1=sum(t > 1 for t in v),
        gt05=sum(t > 0.5 for t in v),
        later_major=sum(r["later_larger"] for r in d),
        clock_delta=max(r["clock_delta"] for r in d),
    )


def review(write=False):
    a = [inspect(r, s) for r, s in partners(source())]
    out = []
    for m in ("all", *SURFACES):
        for label in ("all", *CONDITIONS):
            rows_here = [
                r for r in a if m in ("all", r["mu"]) and label in ("all", r["label"])
            ]
            check(
                len(rows_here)
                == 80 * (3 if m == "all" else 1) * (8 if label == "all" else 1),
                "missing cohort",
            )
            out.append(dict(mu=m, label=label, **counts(rows_here)))
    ref = {
        (r["label"], float(r["mu"]), float(r["rate"]), int(r["phase"])): r
        for r in rows(DEST / "phase.csv")
    }
    check(len(ref) == 960, "partial table")
    for r in a:
        k = tuple(r[x] for x in ("label", "mu", "rate", "phase"))
        close(
            r["d_error"], float(ref[k][r["history"] + "_75_minus_74"]), "history delta"
        )
    for name, values in (("history_pairs", a), ("history_summary", out)):
        p = DEST / (name + ".csv")
        if write:
            tl.table(p, values)
        compare_saved(p, values)
    return out[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    print(json.dumps(review(p.parse_args().write), allow_nan=False))
