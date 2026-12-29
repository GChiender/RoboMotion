"""Regenerate the extreme measured cases without fitting or changing the controller."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from review import BASE, check, key, rows
from full_imu import motion, evaluate

FIELDS = (
    "first_error",
    "gap_turn",
    "short_error",
    "error",
    "relative_error",
    "cycle_wz",
    "cycle_psi_dot",
    "pre_peak",
    "final_peak",
    "max_xy",
    "cycle_rl_n",
    "cycle_rl_20n",
    "cycle_all_n",
    "fine_release",
)


def identity(a):
    return tuple(
        t(x)
        for t, x in zip(
            (int, float, float, int, int, int), key(a, "sign mu r n g m"), strict=True
        )
    )


def choose(records):
    by_id = {identity(r): r for r in records}
    check(
        len(by_id) == len(records) and {k[0] for k in by_id} == {1, -1},
        "missing sign or duplicate record",
    )
    selected = {}
    for sign in (1, -1):
        keys = sorted(k for k in by_id if k[0] == sign)
        for field in FIELDS:
            k = max(keys, key=lambda i: abs(float(by_id[i][field])))
            selected.setdefault(k, []).append(field)
    return selected


def verify_row(raw, again):
    check(raw.keys() == again.keys(), "fields")
    for k in raw:
        check(raw[k] == str(again[k]), ("replay mismatch", k, raw[k], again[k]))


def simulate(k):
    d, p, info = motion(k)
    return evaluate(k, d, p, info)


def run(jobs, out):
    records = rows(BASE / "results/heading_episodes.csv")
    groups = {
        g: [
            {k: v for k, v in r.items() if k != "scope"}
            for r in records
            if (r["scope"] == "new") == (g == "new")
        ]
        for g in ("development", "new")
    }
    by_id = {identity(a): a for rows_ in groups.values() for a in rows_}
    check(len(by_id) == len(records) and len(groups["new"]) == 640, "scope mismatch")
    want = {
        k: (g, fields) for g, x in groups.items() for k, fields in choose(x).items()
    }
    summary = []
    with ProcessPoolExecutor(jobs) as pool:
        for k, a in zip(want, pool.map(simulate, want), strict=True):
            verify_row(by_id[k], a)
            g, f = want[k]
            summary.append(dict(scope=g, extrema=" ".join(f), **a))
    if out:
        with out.open("x", encoding="utf-8-sig", newline="") as f:
            import csv

            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
    print(
        f"{len(summary)} independent reruns covering {sum(len(v[1]) for v in want.values())} extrema, {len(by_id[k])} fields matched per run."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 33))
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    run(args.workers, args.save)
