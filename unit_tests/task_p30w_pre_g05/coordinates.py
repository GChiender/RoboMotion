"""Independent constant-axis causal perturbations. Never sample or update a policy."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv

from pathlib import Path
import sys

import numpy as np
from core_v01.world import World
from restart_map import ZERO, yaw
from affordance import Probe, SCALE, falling
import design_check as design
import timeline as tl
import contact_diag as cd


def straddles(ref, minus, plus):
    return (minus - ref) * (plus - ref) < 0


def test_branch(start, prev, segment, j, value):
    w = deepcopy(start)
    u = np.zeros(16)
    u[j] = value
    ang = []
    count = 0
    limits = 0
    for amp in segment:
        ang.append(yaw(w.data))
        req = (0.0, 0.0, amp)
        if falling(prev, req):
            count += 1
            w.controller.request(u)
        out = w.step(req)
        if amp == 0:
            tl.need(not w.controller.delta.any(), "residual leaked")
        limits += int((abs(out[12:, 1]) >= 15).sum())
        prev = req
    tl.need(count == 18 and len(ang) == 93, "incorrect horizon")
    d = np.degrees(np.unwrap(ang) - ang[0])
    end = w.data.qvel
    return (
        np.median(d[-25:]),
        w.saturation.sum(),
        limits,
        int(np.linalg.norm(end[:3]) >= 0.03 or np.linalg.norm(end[3:6]) >= 0.06),
    )


def collection(indexed):
    ordinal, c, mu, expected = indexed
    v, e, _ = design.plan(c["rate"], c["history"], c["gap"], c["n"])
    w = cd.physical(World(), mu)
    w.controller = Probe(w.joint_range, enabled=True)
    w.reset()
    for _ in range(65):
        w.step(ZERO, "stand")
    for amp in v[:e]:
        w.step((0.0, 0.0, amp))
    tail = (w, (0.0, 0.0, v[e - 1]), v[e:])
    reference, sat, limits, stop = test_branch(*tail, 0, 0.0)
    tl.need(
        abs(reference - expected) < 1e-10 and not (sat + limits + stop),
        "analytical baseline changed",
    )
    rows = []
    for j, axis in enumerate(tl.NAMES):
        lo, sa, la, ta = test_branch(*tail, j, -SCALE)
        hi, sb, lb, tb = test_branch(*tail, j, SCALE)
        rows.append(
            dict(
                case=ordinal,
                **c,
                mu=mu,
                axis=axis,
                reference=reference,
                minus=lo,
                plus=hi,
                half_diff=(hi - lo) / 2,
                shift=(lo + hi) / 2 - reference,
                both_sides=int(straddles(reference, lo, hi)),
                clips_minus=sa,
                clips_plus=sb,
                limit_minus=la,
                limit_plus=lb,
                stop_minus=ta,
                stop_plus=tb,
            )
        )
    return rows


def summary(rows):
    out = []
    for j in range(200):
        pack = rows[j * 48 : (j + 1) * 48]
        for k in range(16):
            ref, a, b = pack[k::16]
            tl.need(
                [x["mu"] for x in (ref, a, b)] == [0.7, 0.5, 0.9]
                and all(
                    x["axis"] == tl.NAMES[k] and x["case"] == j for x in (ref, a, b)
                ),
                "wrong triplet",
            )
            h = np.array([x["half_diff"] for x in (ref, a, b)])
            out.append(
                dict(
                    case=j,
                    axis=tl.NAMES[k],
                    nominal=h[0],
                    lower=h[1],
                    higher=h[2],
                    both_sides=int(all(x["both_sides"] for x in (ref, a, b))),
                    reversed=int(min(h) < 0 < max(h)),
                    min_abs_deg=min(abs(h)),
                )
            )
    return out


def run(path, workers):
    with (path / "plan/解析预检.csv").open(encoding="utf-8-sig") as f:
        previous = list(csv.DictReader(f))
    jobs = []
    for i, c in enumerate(design.design()):
        for mu in design.SURFACES:
            row = previous[len(jobs)]
            tl.need(
                all(row[k] == str(v) for k, v in dict(**c, mu=mu).items()),
                "reference order",
            )
            jobs.append((i, c, mu, float(row["final_deg"])))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(collection, jobs) for r in group]
    triplets = summary(rows)
    tl.table(path / "中速逐轴.csv", rows)
    tl.table(path / "摩擦与方向.csv", triplets)
    clean = [r for r in triplets if r["both_sides"]]
    tl.dump(
        path / "coordinates.json",
        dict(
            comparisons=len(rows),
            zero=len(jobs),
            joint_triples=len(triplets),
            subset=len(clean),
            flips=sum(r["reversed"] for r in triplets),
            subset_flips=sum(r["reversed"] for r in clean),
            counts={k: sum(r[k] for r in rows) for k in list(rows[0])[-6:]},
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
