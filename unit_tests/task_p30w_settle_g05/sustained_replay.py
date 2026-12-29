"""Recheck preserved substeps and append the missing final XY endpoint in a separate run."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import numpy as np
from fixed_time import (
    cases,
    clean,
    rep,
    Transfer,
    Braked,
    sim,
    tl,
    path,
    inspect,
    check,
    select,
    key,
    load_trace,
    rows,
    BASE,
    ID,
    audit as base_audit,
)

OLD = BASE / "sustained"
HERE = BASE / "sustained_inclusive"
LABELS = ("original", "bounded")


def identical(a, b):
    check(a.keys() == b.keys() and "pos" in a, "unequal channels")
    for k, v in a.items():
        y = b[k][:-1] if k == "pos" else b[k]
        check(
            y.dtype == v.dtype and y.shape == v.shape and y.tobytes() == v.tobytes(),
            ("different trajectory", k),
        )
    return True


def one(input):
    label, k = input
    mu, v, shape = k
    raw = rep.synthetic(v, shape)
    w = rep.warm(mu, [], Transfer if label == "original" else Braked)
    rec = sim.Recorder(w, len(raw))
    for x in raw if label == "original" else clean(raw):
        rec.tick(x)
    d = rec.finish()
    d["pos"] = np.vstack([d["pos"], w.data.qpos[:3].copy()])
    identical(load_trace(path(OLD, label, k)), d)
    out = inspect(label, k, d)
    with path(HERE, label, k).open("xb") as f:
        np.savez_compressed(f, **d)
    return out


def audit():
    out, report = base_audit(HERE)
    old = select(
        rows(OLD / "sustained.csv"),
        "branch " + ID,
        [(t, *k) for t, k in product(LABELS, cases())],
    )
    changes = []
    for r in report:
        label = r["branch"]
        k = (float(r["mu"]), float(r["rate"]), r["shape"])
        a = old[key(r, "branch " + ID)]
        check(
            a.keys() == r.keys() and all(r[n] == a[n] for n in a if n != "peak_xy"),
            "more than position changed",
        )
        src = load_trace(path(OLD, label, k))
        check({n: str(v) for n, v in inspect(label, k, src).items()} == a, "old report")
        identical(src, load_trace(path(HERE, label, k)))
        delta = float(r["peak_xy"]) - float(a["peak_xy"])
        check(delta >= 0.0, "inconsistent final displacement")
        if delta:
            changes.append(dict(label=label, key=k, delta_m=delta))
    out["endpoint_changes"] = changes
    check(
        out["original"]["failed"] == 12 and not out["bounded"]["failed"],
        "timed trajectories",
    )
    return out, report


if __name__ == "__main__":
    if sys.argv[1] != "check":
        HERE.mkdir(exist_ok=False)
        with ProcessPoolExecutor(int(sys.argv[1])) as pool:
            tl.table(
                HERE / "sustained.csv", list(pool.map(one, product(LABELS, cases())))
            )
    print(audit()[0])
