"""Keep time, axis and integrated load together for the final-step sensitivity study."""

from pathlib import Path
from tempfile import TemporaryDirectory
from argparse import ArgumentParser
import json
import numpy as np
from review import check, load_trace, rows
from reset_bound import DEST, path, CONTROL, limited, run, LIMIT, plans, jobs, C
from measure import tl
from experiment_audit import compare_saved

METRICS = ("peak", "short", "mean20", "rl_peak", "rl_short", "rl_mean")
LABELS = ("zero", "original", "terminal")


def contact(x):
    check(
        x.shape == (40, 4) and np.isfinite(x).all() and np.all(x >= 0),
        "invalid normal load",
    )
    time, wheel = np.unravel_index(np.argmax(x), x.shape)
    short = np.lib.stride_tricks.sliding_window_view(x, 10, axis=0).mean(axis=2)
    single = x[:, wheel]
    return dict(
        peak=float(x.max()),
        wheel=int(wheel),
        ms=float(time) * 0.5,
        unloaded=int((single == 0).sum()),
        short=float(short.max()),
        mean20=float(x.mean(axis=0).max()),
        same_mean=float(single.mean()),
        same_short=float(short[:, wheel].max()),
        impulse=float(single.sum() * 0.0005),
        rl_peak=float(x[:, 2].max()),
        rl_short=float(short[:, 2].max()),
        rl_mean=float(x[:, 2].mean()),
    )


def verify_target(c, old, bound):
    # On these eight nonzero probes the raw change, if any, is restricted to tick 18.
    eq = changed = 0
    for j, (k, raw) in enumerate(plans(c["rate"]).items()):
        if j == 0:
            continue
        alt = limited(raw)
        check(np.array_equal(raw[:-1], alt[:-1]), "unexpected raw prefix")
        prev = old["delta"][j, 16]
        original = old["targets"][j, 17]

        # Residual.step records (analytic + projected) - analytic, rounded twice.
        # Do not reconstruct the pre-addition analytic frame by subtracting again.
        def proposed(x):
            return prev + np.clip(LIMIT * np.tanh(x) - prev, -C * LIMIT, C * LIMIT)

        def check_addition(z, row, delta):
            final = z["targets"][row, 17]
            recorded = z["delta"][row, 17]
            ulp = np.spacing(abs(final)) + np.spacing(abs(recorded))
            check(np.all(abs(recorded - delta) <= ulp), "rounded residual")

        u, v = proposed(raw[-1]), proposed(alt[-1])
        check_addition(old, j, u)
        if j in (3, 4):
            changed += 1
            expected = bound["targets"][j - 3, 17]
            check_addition(bound, j - 3, v)
            check(
                not np.array_equal(original, expected) and not np.array_equal(u, v),
                "missing difference",
            )
        else:
            eq += 1
            check(np.array_equal(u, v), "different pre-addition residual")
    return eq, changed


def gather():
    a = []
    counts = np.zeros(2, dtype=int)
    for j in jobs():
        i, c, mu, *_ = j
        old = load_trace(path(j, CONTROL))
        bound = load_trace(path(j, DEST))
        counts += verify_target(c, old, bound)
        for s in (0, 1):
            original = old["loads"][3 + s]
            current = bound["loads"][s]
            zero = old["loads"][0]
            for name, x in zip(LABELS, (zero, original, current), strict=True):
                a.append(
                    dict(case=i, mu=mu, sign=2 * s - 1, kind=name, **contact(x[41:]))
                )
    check(tuple(counts) == (3600, 1200), "projection coverage")
    return a


def summarize(a):
    table = []
    for k in METRICS:
        b = np.array([row[k] for row in a]).reshape(-1, 3)
        check(b.shape == (1200, 3), "load coverage")
        for tag, i, j in (
            ("original-zero", 1, 0),
            ("terminal-zero", 2, 0),
            ("terminal-original", 2, 1),
        ):
            diff = b[:, i] - b[:, j]
            peak = int(np.argmax(diff))
            worst = a[peak * 3 + i]
            table.append(
                dict(
                    metric=k,
                    change=tag,
                    from_max=float(b[:, j].max()),
                    to_max=float(b[:, i].max()),
                    delta_max=float(diff.max()),
                    delta_min=float(diff.min()),
                    mean_delta=float(diff.mean()),
                    higher=int((diff > 1.0e-10).sum()),
                    lower=int((diff < -1.0e-10).sum()),
                    case=worst["case"],
                    mu=worst["mu"],
                    sign=worst["sign"],
                )
            )
    return table


def repeats(a):
    hot = {(135, 0.9), (137, 0.9), (139, 0.9), (58, 0.5)}
    for r in a:
        hot.add((r["case"], r["mu"]))
    for r in rows(DEST / "paired.csv"):
        hot.add((int(r["case"]), float(r["mu"])))
    return sorted(hot)


def review(write=False):
    a = gather()
    b = summarize(a)
    for label, grid in (("contacts", a), ("contact_summary", b)):
        file = DEST / (label + ".csv")
        if write:
            tl.table(file, grid)
        compare_saved(file, grid)
    cases = repeats(b)
    receipt = DEST / "contact_verify.csv"
    if write:
        plan = {(j[0], j[2]): j for j in jobs()}
        with TemporaryDirectory() as d:
            for pair in cases:
                j = plan[pair]
                run((j, Path(d)))
                x = load_trace(path(j, Path(d)))
                y = load_trace(path(j, DEST))
                check(
                    set(x) == set(y)
                    and all(v.tobytes() == y[k].tobytes() for k, v in x.items()),
                    "new trace mismatch",
                )
        tl.table(receipt, [dict(case=i, mu=mu, branches=2) for i, mu in cases])
    compare_saved(receipt, [dict(case=i, mu=mu, branches=2) for i, mu in cases])
    return dict(unchanged=3600, rerun=2 * len(cases), changed=1200, contact=b)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--write", action="store_true")
    r = review(p.parse_args().write)
    r.pop("contact")
    print(json.dumps(r))
