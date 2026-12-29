"""Fill the same-direction short-action gap using pre-existing factor levels."""

from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys
from fine_conditions import apply, CONDITIONS
from heading_drivers import reasons, named, verify_row
from review import BASE, check, rows
from measure import tl


def grid():
    return list(
        product(
            [1],
            [0.5, 0.7, 0.9],
            [-1.3, 1.3],
            [139, 150, 163, 181],
            [1, 20, 45],
            [15, 22, 31, 38, 50],
        )
    )


def run(folder, workers, fn=apply, keys=None):
    if keys is None:
        keys = grid()
    jobs = list(product(CONDITIONS, keys))
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, len(jobs), 120):
            a = list(pool.map(fn, jobs[start : start + 120]))
            tl.table(
                folder / f"batch_{start:05d}.csv", sorted(a, key=lambda r: -len(r))
            )
            print(
                start,
                len(a),
                sum(x["failed"] for x in a),
                *(
                    round(max((abs(v[f]) for v in a if f in v), default=-1), 6)
                    for f in ["short_error", "error", "cycle_psi_dot"]
                ),
                flush=True,
            )


def report(folder, keys=None, original=True):
    if keys is None:
        keys = grid()
    a = [r for f in sorted(folder.glob("batch_*.csv")) for r in rows(f)]
    m = {(r["label"], named(r)): r for r in a}
    check(len(m) == len(a) and set(m) == set(product(CONDITIONS, keys)), "queue group")
    overlap = 0
    if original:
        for r in rows(BASE / "results/heading_episodes.csv"):
            k = ("nominal", named(r))
            if k in m:
                check(r["scope"] != "new", "overlap with extra scenarios")
                verify_row(
                    {f: s for f, s in r.items() if f != "scope"},
                    {
                        f: s
                        for f, s in m[k].items()
                        if f not in ("hit", "clearance_m", "label")
                    },
                )
                overlap += 1
    print("overlap", overlap, "issues", sum(bool(reasons(r)) for r in a))
    return m


if __name__ == "__main__":
    folder = BASE / sys.argv[1]
    if len(sys.argv) > 2:
        run(folder, int(sys.argv[2]))
    report(folder)
