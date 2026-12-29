"""Instrument identical schedules from the two carrier restart rejections."""

import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
from support_runs import World, Candidate, CONFIG, cd, simulate, metrics, tl, ZERO
from restart_map import shaped


def rerun(job):
    a, name = job
    rate, mu = float(a["w"]), float(a["mu"])
    n, s, m, p = [int(a[k]) for k in ("n", "sign", "m", "pause")]
    if a["shape"] == "step":
        before = np.r_[np.full(n, rate), np.zeros(p)]
        after = np.r_[np.full(m, rate * s), np.zeros(75)]
        stand = m
    else:
        tl.need(a["shape"] == "smooth", "unexpected counterexample")
        v, j, _ = shaped(rate, s, n, m, p)
        before, after = v[:j], v[j:]
        stand = None
    w = cd.physical(World(controller=Candidate(**CONFIG[name])), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    for v in before[:-1]:
        w.step((0.0, 0.0, v))
    results = []
    modes = ("as_is", "keep", "clear")
    if OUT.name == "lead_check":
        modes += ("lead_keep", "lead_clear")
    for mode in modes if name == "carrier" else ("as_is",):
        b = deepcopy(w)
        if mode != "as_is":
            b.controller.release = False
        b.step((0.0, 0.0, before[-1]))
        if mode.startswith("lead_"):
            b.controller.protect = "lead"
        if mode.endswith("clear"):
            b.controller._forget()
        prior = b.saturation.sum()
        cmd = np.zeros((len(after), 3))
        cmd[:, 2] = after
        status, z = simulate(b, cmd, mu, True, stand)
        size = len(z["yaw"])
        if mode == "as_is" and name == "carrier":
            tl.need(
                status == "attitude_reject" and b.saturation.sum() == int(a["clips"]),
                "failure mismatch",
            )
        if name == "base" or mode in ("keep", "clear"):
            key = (
                "base" if name == "base" else ("forget" if mode == "clear" else "keep")
            )
            match = [
                r
                for r in PAIRS
                if r["action"] == key
                and all(
                    r[k] == a[k]
                    for k in ("mu", "w", "shape", "n", "sign", "m", "pause")
                )
            ]
            tl.need(
                len(match) == 1 and int(match[0]["clips"]) == b.saturation.sum(),
                "pair mismatch",
            )
        row = dict(
            branch=name,
            mode=mode,
            shape=a["shape"],
            pause=p,
            previous_clips=prior,
            status=status,
            refusal_ms=None if status == "complete" else size * 20,
            offset_deg=z["offset"][0] * 360,
            **metrics(z, 0, len(cmd)),
        )
        results.append(row)
        np.savez_compressed(
            OUT / f"{a['shape']}_{name}_{mode}.npz", **z, before=before, after=after
        )
    return results


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    OUT = folder / sys.argv[2]
    OUT.mkdir(exist_ok=False)

    def read(fname):
        with (folder / fname).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    PAIRS = read("edge_pair.csv")
    jobs = [
        (a, name)
        for a in read("edges.csv")
        if a["outcome"] != "complete"
        for name in ("carrier", "base", "tail")
    ]
    tl.need(len(jobs) == 6, "recheck failure list")
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [r for res in pool.map(rerun, jobs) for r in res]
    tl.table(OUT / "failures.csv", rows)
    print("confirmed", len(rows))
