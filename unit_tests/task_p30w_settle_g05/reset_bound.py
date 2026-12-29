"""Diagnostic backward reachability on the previously declared residual fixtures."""

from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from itertools import product
import json
import numpy as np
from clearance_step import (
    plans,
    project,
    jobs,
    path,
    branch,
    measure,
    prefixed,
    rebuild,
    METRICS,
    FLAGS,
    LIMIT,
    MODE,
    PARAM,
    DEST as CONTROL,
)
from review import BASE, check, close, load_trace
from slew_review import released
from measure import tl
from experiment_audit import compare_saved

DEST = BASE / "terminal_bound"
SELECT = (3, 4)
N = PARAM["slowdown_ticks"]
C = PARAM["slew_fraction"]
OBS = "release_jump after_jump after_load after_load_mean after_rl_mean after_rl_peak before_load before_load_mean before_jump peak_error error peak_xy tilt peak_rate".split()


def limited(proposal):
    check(
        proposal.shape == (N, 16)
        and np.isfinite(proposal).all()
        and N == 18
        and C == 0.25,
        "action",
    )
    result = proposal.copy()
    for j in range(N):
        cap = (N - j) * C
        if cap < 1:
            # Equivalent open-loop test input in raw space, never a behavior label.
            limit = np.arctanh(cap)
            result[j] = np.clip(proposal[j], -limit, limit)
    return result


def same(rate):
    changed = []
    for j, (k, p) in enumerate(plans(rate).items()):
        a = project(p)[0]
        b = project(limited(p))[0]
        check(np.array_equal(a[:-1], b[:-1]), "early change to development probe")
        if not np.array_equal(a, b):
            check(k[0] == "hold" and k[1] == 2, "unexpected probe difference")
            changed.append(j)
    check(tuple(changed) == SELECT, "paired audit")
    return len(changed)


def check_record(job, original, z):
    i, c, mu, *_ = job
    ref = rebuild(job, original)
    check(
        len(z) == 5
        and all(
            z[k].shape == (2, *original[k].shape[1:]) and np.isfinite(z[k]).all()
            for k in ("tau", "loads", "targets", "delta", "score")
        ),
        "counterfactual data",
    )
    check(np.all(z["loads"] >= 0), "negative load")
    out = []
    for a, j in enumerate(SELECT):
        mode, n, sign = MODE[j]
        h = plans(c["rate"])[mode, n, sign]
        d = {k: v[a] for k, v in z.items()}
        for key in ("targets", "delta"):
            check(
                np.array_equal(d[key][:17], original[key][j, :17]),
                "different first 17 frames",
            )
        for key in ("tau", "loads"):
            check(
                np.array_equal(d[key][0], original[key][j, 0]),
                "different physical origin",
            )
        nominal = original["targets"][j, 17] - original["delta"][j, 17]
        close(d["targets"][17] - d["delta"][17], nominal, "changed analytic frame")
        q = d["delta"] / LIMIT
        close(q[:18], project(limited(h))[0], "unexpected projection")
        check(
            not q[18:].any()
            and np.max(abs(np.diff(q, axis=0, prepend=np.zeros((1, 16)))))
            <= C + 1.0e-12,
            "reset slew",
        )
        m = dict(zip(METRICS, d["score"], strict=True))
        for field in FLAGS:
            check(m[field].is_integer() and m[field] >= 0, "flag")
            m[field] = int(m[field])
        check(
            m["issue"]
            == int(
                bool(
                    m["pre"]
                    or m["wheel"]
                    or m["clips"]
                    or not m["quiet"]
                    or m["peak_rate"] > 1.3
                )
            ),
            "issue",
        )
        close(m["reset"], 0.1 * np.mean(q[17] ** 2), "reset")
        r = dict(
            case=i,
            mu=mu,
            sign=sign,
            rate=c["rate"],
            gap=c["gap"],
            history=c["history"],
            base_reset=ref[j]["reset_peak"],
            end_reset=max(abs(q[17])),
            **m,
            **measure(d),
            **released(d["tau"]),
            error=abs(m["final"] - m["goal"]),
        )
        for tag, o in (("base", j), ("zero", 0)):
            before = dict(
                **ref[o],
                **released(original["tau"][o]),
                error=abs(ref[o]["final"] - ref[o]["goal"]),
            )
            for field in OBS:
                r[tag + "_" + field] = before[field]
                r[tag + "_diff_" + field] = r[field] - before[field]
        out.append(r)
    return out


def run(item):
    job, dest = item
    i, c, mu, *_ = job
    original = load_trace(path(job, CONTROL))
    w, seq = prefixed(job)
    actions = plans(c["rate"])
    a = [branch(w, seq, limited(actions[MODE[j]])) for j in SELECT]
    z = {k: np.stack([r[k] for r in a]) for k in a[0]}
    records = check_record(job, original, z)
    with path(job, dest).open("xb") as f:
        np.savez_compressed(f, **z)
    return records


def summarize(a):
    expected = set(product(range(200), (0.5, 0.7, 0.9), (-1, 1)))
    check(
        len(a) == len(expected) == 1200
        and {(r["case"], r["mu"], r["sign"]) for r in a} == expected,
        "motion pairing",
    )
    rows = []
    for label in ("base", "zero"):
        for k in OBS:
            x = np.array([r[k] for r in a])
            y = np.array([r[label + "_" + k] for r in a])
            d = x - y
            worse = a[int(d.argmax())]
            rows.append(
                dict(
                    reference=label,
                    field=k,
                    lower=int((d < -1e-10).sum()),
                    higher=int((d > 1e-10).sum()),
                    orig_mean=float(y.mean()),
                    mean=float(x.mean()),
                    orig_max=float(y.max()),
                    maximum=float(x.max()),
                    max_increase=float(max(d)),
                    max_reduction=float(-min(d)),
                    case=worse["case"],
                    mu=worse["mu"],
                    sign=worse["sign"],
                )
            )
    return rows


def review(write=False):
    for s in (-0.36, 0.36):
        same(s)
    ready = jobs()
    check(set(DEST.glob("*.npz")) == {path(j, DEST) for j in ready}, "pressure records")
    a = []
    for j in ready:
        a.extend(
            check_record(j, load_trace(path(j, CONTROL)), load_trace(path(j, DEST)))
        )
    s = summarize(a)
    for k, t in (("details", a), ("paired", s)):
        f = DEST / (k + ".csv")
        if write:
            tl.table(f, t)
        compare_saved(f, t)
    return dict(
        comparisons=len(a),
        unchanged=3600,
        failed=sum(r["issue"] for r in a),
        reset_peak=max(r["end_reset"] for r in a),
        zero_clips=sum(r["clips"] for r in a),
        meaningful=s[:6],
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--write", action="store_true")
    p.add_argument("--workers", type=int, default=2, choices=range(1, 31))
    args = p.parse_args()
    if args.write:
        for rate in (-0.36, 0.36):
            same(rate)
        ready = jobs()
        DEST.mkdir(exist_ok=False)
        with ProcessPoolExecutor(args.workers) as pool:
            for i, r in enumerate(pool.map(run, [(j, DEST) for j in ready]), 1):
                if i % 50 == 0:
                    print(i, len(ready), flush=True)
    b = review(args.write)
    del b["meaningful"]
    print(json.dumps(b))
