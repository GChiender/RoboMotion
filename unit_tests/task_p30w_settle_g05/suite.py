"""Replay comparison, independently scored, archived source read only."""

from itertools import product, chain
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from measure import sim, tl, ROOT, angle, Profile, Plan
from waypoints import waypoints


def keys(group):
    if group == "waypoints":
        return list(waypoints())
    if group == "add":
        return list(
            product(
                ["angle", "both"],
                [0.5, 0.7, 0.9],
                [-1.3, 1.3],
                [141, 152, 167, 182],
                [19, 36, 57, 84, 112, 157, 183, 233],
            )
        )
    if group == "extra":
        return list(
            product(
                ["angle", "both"],
                [0.5, 0.6, 0.7, 0.8, 0.9],
                [-1.3, 1.3],
                [136, 155, 177],
                [14, 28, 38, 62, 78, 90, 120, 167, 205],
            )
        )
    if group == "focus":
        return list(
            product(
                ["angle", "both"], [0.5, 0.7, 0.9], [-1.3, 1.3], [150], [25, 50, 150]
            )
        )
    return list(sim.matrix(group))


def job(args):
    group, k, save = args
    try:
        return dict(group=group, **angle(k, out=save))
    except (ValueError, AssertionError) as e:
        return dict(
            group=group, mode=k[0], mu=k[1], r=k[2], n=k[3], m=k[4], status=repr(e)
        )


def summarize(rr):
    for group in dict.fromkeys(r["group"] for r in rr):
        allr = [r for r in rr if r["group"] == group]
        rows = [r for r in allr if r["status"] == "released"]
        if not rows:
            continue
        print(
            group,
            len(allr),
            len(rows),
            "bad",
            sum(
                bool(
                    abs(r["error"]) > 2
                    or not r["quiet500"]
                    or max(r["cycle_wz"], r["cycle_psi_dot"]) > 1.3
                    or r["clips"]
                    or r["wheel"]
                    or r["pre"]
                )
                for r in rows
            ),
            "max",
            *[
                round(max(abs(r[k]) for r in rows), 4)
                for k in (
                    "error",
                    "tail_deg",
                    "cycle_wz",
                    "cycle_psi_dot",
                    "cycle_rl_n",
                    "max_xy",
                    "clips",
                    "pre",
                    "wheel",
                )
            ],
            flush=True,
        )


def run(out, groups, workers=18):
    out.mkdir(parents=True, exist_ok=False)
    tasks = [
        (g, k, out if g in ("cases", "short") else None)
        for g in groups
        for k in keys(g)
    ]
    with ProcessPoolExecutor(workers) as p:
        rr = []
        for row in p.map(job, tasks):
            rr.append(row)
            if not len(rr) % 100:
                print(len(rr), "/", len(tasks), flush=True)
    tl.table(out / "scores.csv", rr)
    summarize(rr)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], sys.argv[2:])
