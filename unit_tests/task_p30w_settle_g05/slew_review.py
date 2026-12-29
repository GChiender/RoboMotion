"""Audit actual actuator torque and wheel loading on either side of the G05 residual reset."""

from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from argparse import ArgumentParser
import json
import numpy as np
from clearance_step import jobs, path, MODE, DEST, execute, rebuild, law, World
from experiment_audit import compare_saved
from measure import tl
from review import check, load_trace
from delay_check import delays

GROUPS = ("hip", "thigh", "calf", "wheel")
LAG = np.rint(delays("nominal") * 2).astype(int)
METRICS = (
    "release_jump",
    "after_jump",
    "after_load",
    "after_rl_mean",
    "peak_rate",
    "peak_error",
    "error",
    "peak_xy",
    "tilt",
)


def released(tau):
    check(tau.shape == (81, 16) and np.isfinite(tau).all(), "bad torque")
    # Row 0 is the final substep before the two measured frames.
    # Row 41 is first substep with the zero command for a zero-latency joint.
    ix = np.arange(16)
    jump = abs(tau[41 + LAG, ix] - tau[40 + LAG, ix])
    return dict(
        release_jump=float(jump.max()),
        release_axis=int(jump.argmax()),
        **{
            "release_" + k: float(max(v))
            for k, v in zip(GROUPS, jump.reshape(4, 4), strict=True)
        },
    )


def attention(a):
    check(len(a) > 0, "empty results")

    def pair(r):
        return r["case"], r["mu"]

    out = {
        pair(max(a, key=lambda v: v[f]))
        for f in (
            "release_jump",
            "after_jump",
            "after_load",
            "after_rl_mean",
            "error",
            "peak_rate",
        )
    }
    out.update(pair(r) for r in a if r["issue"])
    return out


def summarize(group, mode, a):
    check(len(a) in (400, 1200), "missing paired motions")
    failed = sum(r["issue"] for r in a)
    check(
        len({r["rate_limited"] for r in a}) == 1
        and len({r["reset_above"] for r in a}) == 1,
        "asymmetry",
    )
    s = dict(
        group=group,
        mode=mode,
        n=len(a),
        failed=failed,
        unsettled=sum(1 - r["quiet"] for r in a),
        motor_clips=sum(r["clips"] for r in a),
        target_limits=sum(r["pre"] + r["wheel"] for r in a),
        over_rate=sum(r["peak_rate"] > 1.3 for r in a),
        slew_positions=a[0]["rate_limited"],
        reset_above=a[0]["reset_above"],
        reset_peak=max(r["reset_peak"] for r in a),
    )
    for k in METRICS:
        x = np.array([r[k] for r in a])
        d = np.array([r[k + "_diff"] for r in a])
        s.update(
            {
                k + "_" + n: v
                for n, v in dict(
                    mean=float(x.mean()),
                    max=float(x.max()),
                    mean_diff=float(d.mean()),
                    p95_diff=float(np.percentile(d, 95)),
                    max_diff=float(d.max()),
                    higher=int((d > 1e-10).sum()),
                    lower=int((d < -1e-10).sum()),
                ).items()
            }
        )
    return s


def report(a):
    expected = {(i, m, *k) for i, m, k in product(range(200), (0.5, 0.7, 0.9), MODE)}
    actual = {(r["case"], r["mu"], r["mode"], r["n"], r["sign"]) for r in a}
    check(len(a) == len(expected) and actual == expected, "duplicates or missing")
    ref = {(r["case"], r["mu"]): r for r in a if r["n"] == 0}
    for r in a:
        zero = ref[(r["case"], r["mu"])]
        check(
            not zero["issue"]
            and all(zero[k] == r[k] for k in ("rate", "history", "gap")),
            "unmatched reference",
        )
        for k in METRICS:
            r[k + "_diff"] = float(r[k] - zero[k])
    table = []
    extremes = []
    for mu in ("all", 0.5, 0.7, 0.9):
        allowed = [r for r in a if mu in ("all", r["mu"])]
        for name, n in product(("hold", "switch"), (1, 2)):
            b = [r for r in allowed if (r["mode"], r["n"]) == (name, n)]
            tag = f"{name}_{n}"
            table.append(summarize(mu, tag, b))
            if mu == "all":
                for k in METRICS:
                    for field in (k, k + "_diff"):
                        q = max(b, key=lambda r: r[field])
                        extremes.append(
                            dict(
                                measure=field,
                                value=q[field],
                                zero_value=q[k] - q[k + "_diff"],
                                **{
                                    key: q[key]
                                    for key in (
                                        "case",
                                        "mu",
                                        "history",
                                        "gap",
                                        "rate",
                                        "mode",
                                        "n",
                                        "sign",
                                        "issue",
                                        "release_axis",
                                        "after_axis",
                                        "after_step",
                                    )
                                },
                            )
                        )
    return table, extremes


def rerun(pair):
    j, dest = pair
    execute((j, dest))
    existing = load_trace(path(j, DEST))
    repeat = load_trace(path(j, dest))
    check(
        set(existing) == set(repeat)
        and all(repeat[k].tobytes() == v.tobytes() for k, v in existing.items()),
        "non-deterministic step",
    )
    return dict(case=j[0], mu=j[2], motions=9, arrays=len(existing))


def review(write=False, workers=1):
    ready = jobs()
    check(
        len(ready) == 600 and set(DEST.glob("*.npz")) == {path(j, DEST) for j in ready},
        "coverage",
    )
    check(np.array_equal(World().delay, LAG), "delay mismatch")
    l = law()
    compare_saved(DEST / "law.csv", l)
    a = []
    index = {(j[0], j[2]): j for j in ready}
    for job in ready:
        z = load_trace(path(job, DEST))
        for r, tau in zip(rebuild(job, z), z["tau"], strict=True):
            a.append(dict(**r, **released(tau), error=abs(r["final"] - r["goal"])))
    s, extreme = report(a)
    cases = sorted(attention(a) | {(r["case"], r["mu"]) for r in extreme})
    for fn, table in (("steps", a), ("summary", s), ("extremes", extreme)):
        p = DEST / (fn + ".csv")
        if write:
            tl.table(p, table)
        compare_saved(p, table)
    repeat = DEST / "repeated.csv"
    if write:
        with TemporaryDirectory() as temp, ProcessPoolExecutor(workers) as workers_pool:
            b = list(workers_pool.map(rerun, [(index[k], Path(temp)) for k in cases]))
        tl.table(repeat, b)
    compare_saved(repeat, [dict(case=i, mu=m, motions=9, arrays=6) for i, m in cases])
    return dict(
        trajectories=len(a),
        repeated=len(cases) * 9,
        failed=sum(r["issue"] for r in a),
        slew_first=l[0]["slew"],
        slew_last=l[-1]["slew"],
        reset_any=l[-1]["reset_any"],
        avg_limited=sum(row["expected_axes"] for row in l),
        fixed=s[:4],
    )


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 31), default=1)
    args = parser.parse_args()
    result = review(args.write, args.workers)
    result.pop("fixed")
    print(json.dumps(result))
