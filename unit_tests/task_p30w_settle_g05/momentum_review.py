"""Cross-check all post-release contacts with the independent 5 ms trajectory."""

from argparse import ArgumentParser
from statistics import fmean
from itertools import product
import numpy as np
import json
import mid_times as mt
import mid_momentum as mm
from mid_momentum import RATES, SURFACES, QUEUES
from review import check, close, load_trace
from experiment_audit import compare_saved
from measure import tl


def summarize(rows):
    check(len(rows) > 0, "empty group")
    mean = lambda k: fmean(abs(r[k]) for r in rows)
    peak = lambda k: max(abs(r[k]) for r in rows)

    def same(k, l="angle"):
        return sum(int(r[k] * r[l] > 0) for r in rows)

    return dict(
        count=len(rows),
        outside=sum(int(abs(r["error"]) > 2) for r in rows),
        motion_with_entry=same("momentum0"),
        motion_with_spin=same("spin"),
        braking_impulse=sum(int(r["impulse"] * r["momentum0"] < 0) for r in rows),
        peak_contact_mismatch=peak("torque_residual"),
        peak_abs_discrete=peak("impulse_residual"),
        peak_abs_yaw=peak("angle_residual"),
        peak_other=peak("other"),
        **{
            "mean_abs_" + k: mean(k)
            for k in (
                "angle",
                *RATES,
                "other",
                "impulse",
                "impulse_cancel",
                "momentum0",
                "momentum_end",
            )
        },
    )


def paired(a):
    groups = {}
    for r in a:
        k = (r["stage"], r["mu"], r["case"])
        row = groups.setdefault(k, {})
        check(r["label"] in QUEUES and r["label"] not in row, "unexpected or duplicate")
        close(
            sum(r[s] for s in RATES) + r["angle_residual"], r["angle"], "mismatched sum"
        )
        row[r["label"]] = r
    out = []
    for (stage, mu, i), g in sorted(groups.items()):
        check(set(g) == set(QUEUES), "missing pair")
        a, b = (g[k] for k in QUEUES)
        check(a["rate"] == b["rate"], "different action")
        flip = lambda k: int(a[k] * b[k] < 0)
        out.append(
            dict(
                stage=stage,
                mu=mu,
                case=i,
                rate=a["rate"],
                motion_flip=flip("angle"),
                entry_flip=flip("momentum0"),
                spin_flip=flip("spin"),
                error_flip=flip("error"),
                **{
                    "delta_" + k: b[k] - a[k]
                    for k in ("angle", "error", *RATES, "other", "momentum0", "impulse")
                },
            )
        )
    return out


def full():
    cases = mm.jobs()
    dest = mm.DEST
    check((dest / "identity.txt").read_text() == mm.identity(cases), "stale run")
    check(
        not list(dest.glob("*.part"))
        and {mt.path(j, dest) for j in cases} == set(dest.glob("*.npz")),
        "missing reruns",
    )
    for j in cases:
        z = load_trace(mt.path(j, dest))
        old = load_trace(mt.path(j))
        check(
            all(np.array_equal(v, z[k]) for k, v in old.items()),
            "trajectory or command changed",
        )
        yield from mm.analyze(j, z)


def review(write=False):
    a = list(full())
    s = []
    for t, m, w in product(QUEUES, SURFACES, ("first100", "later")):
        g = [r for r in a if (r["label"], r["mu"], r["stage"]) == (t, m, w)]
        check(len(g) == 200, "missing cohort")
        for name, subset in (
            ("all", g),
            ("outside", [r for r in g if abs(r["error"]) > 2]),
        ):
            s.append(dict(label=t, mu=m, stage=w, subset=name, **summarize(subset)))
    b = paired(a)
    check((len(a), len(b), len(s)) == (2400, 1200, 24), "bad counts")
    for key, rows in (("profiles", a), ("paired", b), ("summary", s)):
        location = mm.DEST / (key + ".csv")
        if write:
            tl.table(location, rows)
        compare_saved(location, rows)
    return {
        k: summarize([r for r in a if r["stage"] == k]) for k in ("first100", "later")
    }


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    print(json.dumps(review(p.parse_args().write), allow_nan=False))
