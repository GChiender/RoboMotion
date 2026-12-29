"""Count every delayed motion, including failed and repeated ones, for the final local review."""

from collections import Counter
from itertools import product
import numpy as np
from review import BASE, rows, check, finite, close
from heading_drivers import named, reasons, CONDITIONS, inputs, check_matrix
from heading_repeat import verify_row
from joint_guard import candidates, data
from short_extension import grid as shortgrid
from servo_preview import grid as near


def ident(r):
    return (r["label"], named(r))


def detail(a):
    b = {ident(r): r for r in a}
    check(len(a) == len(b) > 0, "empty or duplicated queue input")
    return b


def combine(master, subset):
    overlap = 0
    for k, v in subset.items():
        if k in master:
            verify_row(master[k], v)
            overlap += 1
        else:
            master[k] = v
    return overlap


def base():
    a = rows(BASE / "results/heading_episodes.csv")
    return {
        tag: [
            {"label": "nominal", **{n: q for n, q in r.items() if n != "scope"}}
            for r in a
            if (r["scope"] == "new") == (tag == "new")
        ]
        for tag in ("dev", "new")
    }


def extra():
    return list(
        product(
            [-1, 1],
            [0.56, 0.63, 0.74, 0.84],
            [-1.3, 1.3],
            [144, 184],
            [1, 3, 10, 25, 46],
            [19, 47, 90, 165],
        )
    )


def cases(stages):
    groups = inputs()
    baseline = base()
    selected = {
        "near": near(),
        "focus": candidates(),
        "short": shortgrid(),
        "stress": sorted(groups["focus"]),
        "new": sorted(groups["new"]),
        "extra": extra(),
    }
    grid = set(extra())
    development = {named(r) for v in baseline.values() for r in v}
    check(
        len(grid) == 640
        and grid.isdisjoint(development | set(near() + candidates() + shortgrid())),
        "unseen grid overlap",
    )
    seen = set()
    jobs = []
    for tag in stages:
        if tag == "dev":
            seq = [ident(r) for r in baseline[tag]]
        else:
            seq = product(CONDITIONS, selected[tag])
        for key in seq:
            if key not in seen:
                jobs.append(key)
                seen.add(key)
    return jobs


def summarize(a, all_delays=True):
    index = detail(a)
    keys = {key[1] for key in index}
    check(all(label in CONDITIONS for label, _ in index), "unknown queue")
    if all_delays:
        check(
            set(index) == set(product(CONDITIONS, keys)), "incomplete timing coverage"
        )
    bad = {k: issues for k, r in index.items() if (issues := reasons(r))}
    valid = [r for r in a if r["status"] == "released"]
    check(valid, "no motion")
    for r in valid:
        close(
            float(r["error"]),
            float(r["first_error"]) + float(r["gap_turn"]) + float(r["relative_error"]),
            "terminal convention",
        )
        finite(
            r,
            "first_error error short_error cycle_wz cycle_psi_dot max_xy pre_peak final_peak cycle_rl_20n cycle_rl_n",
        )
        if "max_delta" in r:
            nr, early, maxq, bias, discard = finite(
                r, "corrections early max_delta bounded_bias discarded"
            )
            check(
                0 <= early <= nr
                and (nr > 0 or maxq == 0.0)
                and (bias > 0) == (discard > 0.0),
                "correction evidence",
            )
    err = np.array([abs(float(r["error"])) for r in valid])
    return dict(
        count=len(a),
        motions=len(keys),
        failed=len(bad),
        affected=len({k for _, k in bad}),
        failure_types=dict(Counter(y for v in bad.values() for y in v)),
        completed=len(valid),
        above_one=int(sum(err > 1.0)),
        mean_abs=float(err.mean()),
        p95=float(np.quantile(err, 0.95)),
        **{
            field: max(abs(float(r[field])) for r in valid)
            for field in "first_error short_error error max_xy cycle_wz cycle_psi_dot pre_peak final_peak cycle_rl_20n cycle_rl_n cycle_all_n".split()
        },
        **{
            "active_" + field: sum(float(r.get(field, 0)) > 0 for r in valid)
            for field in ("corrections", "early", "bounded_bias", "intersected")
        },
    )


def verify(folder, stages, variant):
    d = data(folder)
    want = set(cases(stages))
    found = detail(d)
    check(
        set(found) == want and all(r["version"] == variant for r in d),
        ("coverage", len(found), len(want)),
    )
    return summarize(d, all_delays="dev" not in stages)


def original():
    d = [
        r
        for f in sorted((BASE / "short_extension").glob("batch_*.csv"))
        for r in rows(f)
    ]
    check(set(detail(d)) == set(cases(["short"])), "unequal original short")
    first = data(BASE / "first_combination")
    check(set(detail(first)) == set(cases(["focus"])), "unequal first version")
    return dict(
        short=summarize(d),
        first=summarize(first),
        focus=verify(BASE / "near_combination", ["focus"], "local"),
    )
