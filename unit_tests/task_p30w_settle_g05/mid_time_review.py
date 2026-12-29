"""Read-only 5 ms diagnostics of the original 18 + 75 tick stopping objective."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from statistics import fmean
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from mid_times import DEST, joblist, assess, load_trace, path, yaw_radians, CONDITIONS
from mid_map import SURFACES, HISTORY
from review import check, close
from experiment_audit import compare_saved
from measure import tl


def timing(angle, goal):
    check(
        angle.shape == (373,) and np.isfinite(angle).all() and np.isfinite(goal),
        "bad yaw series",
    )
    post = abs(angle[72:] - goal)
    idx = np.flatnonzero(post > 2)
    return dict(
        first_gt2_ms=5 * int(idx[0]) if idx.size else -1,
        last_gt2_ms=5 * int(idx[-1]) if idx.size else -1,
        samples_gt2=int(idx.size),
        peak_5ms=float(post.max()),
    )


def describe(r):
    a, b, c, bc, e = [
        float(r[k]) for k in ("at_zero", "first100", "later", "coast", "error")
    ]
    close([b + c, a + b + c], [bc, e], "inconsistent residual")
    v = a + b
    return dict(
        **r,
        at100=v,
        path="".join("1" if abs(x) > 2 else "0" for x in [a, v, e]),
        widened=int(abs(e) > abs(a)),
        narrowed=int(abs(e) < abs(a)),
        reversed=int(a * e < 0),
        opposite=int(e * r["rate"] < 0),
    )


def aggregate(a):
    check(len(a) > 0, "empty group")
    bad = [r for r in a if abs(r["error"]) > 2]
    mean = lambda k, g=a: fmean(abs(r[k]) for r in g)
    count = lambda k: sum(int(r[k]) for r in a)
    paths = Counter(r["path"] for r in a)
    return dict(
        trials=len(a),
        out0=sum(abs(r["at_zero"]) > 2 for r in a),
        out100=sum(abs(r["at100"]) > 2 for r in a),
        out_end=len(bad),
        late_cross=paths["001"] + paths["101"],
        recover100=paths["010"] + paths["110"],
        recover0=paths["100"] + paths["110"],
        widened=count("widened"),
        narrowed=count("narrowed"),
        reversed=count("reversed"),
        opposite=count("opposite"),
        transient_gt2=sum(r["peak_5ms"] > 2 for r in a),
        mae0=mean("at_zero"),
        mae100=mean("at100"),
        mae_end=mean("error"),
        mae_first100=mean("first100"),
        mae_later=mean("later"),
        mae_coast=mean("coast"),
        mae_later_bad=mean("later", bad) if bad else "",
        max_abs_end=max(abs(r["error"]) for r in a),
        **{"path_" + p: paths[p] for p in sorted(format(j, "03b") for j in range(8))},
    )


def difference(a, b):
    keys = ("at_zero", "first100", "later", "error")
    x, y, z, d = (float(b[k]) - float(a[k]) for k in keys)
    close(x + y + z, d, "delta cross-check")
    return dict(
        diff0=x,
        diff100=y,
        diff_later=z,
        diff_end=d,
        smaller=int(abs(b["error"]) < abs(a["error"])),
        sign_flip=int(b["error"] * a["error"] < 0),
    )


def verify_keys(keys):
    check(
        len(keys) == 4800
        and set(keys) == set(product(CONDITIONS, range(200), SURFACES)),
        "incomplete or duplicated profiles",
    )


def groups(a):
    for tag in ("all", *CONDITIONS):
        s = a if tag == "all" else [r for r in a if r["label"] == tag]
        for mu in ("all", *SURFACES):
            h = s if mu == "all" else [r for r in s if r["mu"] == mu]
            for rate in ("all", -0.36, 0.36):
                y = h if rate == "all" else [r for r in h if r["rate"] == rate]
                yield dict(label=tag, mu=mu, rate=rate, **aggregate(y))


def phase_hist(a):
    by = {}
    for r in a:
        k = tuple(r[x] for x in ("label", "mu", "rate", "phase"))
        by.setdefault(k, {})[r["history"], r["gap"]] = r
    check(len(by) == 960, "missing phase cells")
    for (tag, mu, rate, phase), s in sorted(by.items()):
        check(
            set(s) == set(HISTORY) and len({r["n"] for r in s.values()}) == 1,
            "history or phase length",
        )
        st = list(s.values())
        err = [r["error"] for r in st]
        yield dict(
            label=tag,
            mu=mu,
            rate=rate,
            phase=phase,
            n=st[0]["n"],
            range_error=max(err) - min(err),
            same_75_minus_74=s["same", 75]["error"] - s["same", 74]["error"],
            opposite_75_minus_74=s["opposite", 75]["error"]
            - s["opposite", 74]["error"],
            **aggregate(st),
        )


def compare_queues(a):
    d = {(r["case"], r["mu"]): r for r in a if r["label"] == "nominal"}
    for r in a:
        if r["label"] == "nominal":
            continue
        b = d[r["case"], r["mu"]]
        check(
            all(r[k] == b[k] for k in ("rate", "phase", "n", "history", "gap", "goal")),
            "different history",
        )
        yield dict(label=r["label"], mu=r["mu"], case=r["case"], **difference(b, r))


def read_all():
    tasks = joblist()
    verify_keys([(tag, i, m) for tag, i, _, m, *_ in tasks])
    check(
        not list(DEST.glob("*.part"))
        and set(DEST.glob("*.npz")) == {path(j) for j in tasks},
        "unexpected or missing input",
    )
    import mid_times

    check(
        (DEST / "identity.txt").read_text()
        == sha256(
            (repr(tasks) + Path(mid_times.__file__).read_text()).encode()
        ).hexdigest(),
        "input identity",
    )
    for j in tasks:
        z = load_trace(path(j))
        r = assess(j, z)
        theta = np.degrees(yaw_radians(z))
        t = timing(theta, r["goal"])
        check(t["peak_5ms"] >= r["peak"] - 1e-10, "missed sample")
        yield describe({**r, **t})


def review(write=False):
    a = list(read_all())
    b = list(groups(a))
    c = list(phase_hist(a))
    d = list(compare_queues(a))
    check((len(a), len(b), len(c), len(d)) == (4800, 108, 960, 4200), "dimensions")
    for name, data in (("profiles", a), ("summary", b), ("phase", c), ("paired", d)):
        dest = DEST / (name + ".csv")
        if write:
            tl.table(dest, data)
        compare_saved(dest, data)
    g = [r for r in b if r["rate"] == "all" and r["mu"] == "all"]
    check(
        [g[1][k] for k in ("label", "out0", "out100", "out_end")]
        == ["nominal", 0, 40, 140],
        "historical counts",
    )
    return {
        "out0_100_end": {
            r["label"]: [r[k] for k in ("out0", "out100", "out_end")] for r in g
        },
        "worst": g[0]["max_abs_end"],
        "pairs": len(d),
        "phase_cells": len(c),
        "paths": {k: v for k, v in g[0].items() if k.startswith("path_")},
    }


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    print(json.dumps(review(p.parse_args().write), allow_nan=False, ensure_ascii=False, default=lambda v: v.item()))
