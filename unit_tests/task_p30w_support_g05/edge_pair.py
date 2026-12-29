"""Counterfactual switch on either side of each observed quiet boundary."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from copy import deepcopy
from pathlib import Path
import sys
from restart_scan import tail, shaped, pauses, ZERO, Candidate, CONFIG, World, cd, tl


def generate(group):
    first, second = group
    shape = first["shape"]
    n, sign, m, gap = [int(first[k]) for k in ("n", "sign", "m", "pause")]
    mu, rate = float(first["mu"]), float(first["w"])
    tl.need(
        int(second["pause"]) == gap + 1
        and first["held"] != "0"
        and second["held"] == "0",
        "edge split",
    )
    if shape == "smooth":
        v, j, _ = shaped(rate, sign, n, m, gap)
        before = v[:j]
        after = v[j:]
    else:
        before = [x[2][2] for x in pauses.motion(rate, shape)] + [0.0] * gap
        after = [x[2][2] for x in pauses.motion(rate * sign, shape)] + [0.0] * 75
    rows = []
    for name in (first["branch"], "base"):
        w = cd.physical(World(controller=Candidate(**CONFIG[name])), mu)
        for _ in range(65):
            w.step(ZERO, "stand")
        for v in before:
            w.step((0.0, 0.0, v))
        # Prevent automatic deletion at the edge. The on/off intervention
        # below is made immediately before the first new request.
        if name != "base":
            w.controller.release = False
        for extra, ref in enumerate((first, second)):
            if extra:
                w.step(ZERO)
            for action in ("keep", "forget") if name != "base" else ("base",):
                f = deepcopy(w)
                if action == "forget":
                    f.controller._forget()
                r = tail(f, after, shape != "smooth")
                if (extra, action) in ((0, "keep"), (1, "forget")):
                    tl.need(
                        r["outcome"] == ref["outcome"]
                        and r["clips"] == int(ref["clips"]),
                        "refusal/clip mismatch",
                    )
                    if r["outcome"] == "complete":
                        tl.need(
                            r["second_deg"] == float(ref["second_deg"]),
                            "replay divergence",
                        )
                rows.append(
                    dict(
                        action=action,
                        shape=shape,
                        w=rate,
                        mu=mu,
                        sign=sign,
                        n=n,
                        m=m,
                        extra=extra,
                        pause=gap + extra,
                        offset_memory=w.controller.elapsed,
                        **r,
                    )
                )
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1])
    with (out / "edges.csv").open(encoding="utf-8-sig") as handle:
        groups = defaultdict(list)
        for r in csv.DictReader(handle):
            if r["branch"] in ("tail", "carrier"):
                groups[
                    tuple(r[k] for k in ("shape", "w", "mu", "sign", "n", "m"))
                ].append(r)
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = [r for group in pool.map(generate, groups.values()) for r in group]
    tl.table(out / "edge_pair.csv", rows)
    print("paired", len(rows))
