"""Extra deterministic cost verification on all potentially qualifying delay contrasts."""

import sys
from itertools import product
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from objective import DRIFT, run_motion, patterns, PARTS, World, Overlay, contract
from review import BASE, ROOT, check, close, finite, rows, key, select, compare_dump
from measure import tl
from delay_check import CONDITIONS, delays
from contrast_report import SURFACES

COMBO = "case mode window sign"
FIELDS = "angle_gain return_gain peak_gain xy_gain tilt_gain"
CAT = ["angle", "better_return", "joint", "strict"]


def signed(a):
    return tuple(map(str, key(a, COMBO)))


def aggregate(groups):
    """One signed, timed direction must work unchanged in every supplied group."""
    reference = None
    gain = {}
    for g in groups:
        local = {}
        for r in g:
            k = signed(r)
            check(k not in local, "duplicate action")
            local[k] = np.array(finite(r, FIELDS))
        check(
            reference is None or local.keys() == reference,
            "incomplete signed comparison",
        )
        reference = local.keys()
        for k, v in local.items():
            gain[k] = np.minimum(gain.get(k, v), v)
    check(reference is not None, "empty simulation")
    out = []
    for k, (da, dr, dp, dx, dt) in gain.items():
        ok = da > DRIFT and dr > DRIFT
        out.append(
            dict(zip(COMBO.split(), k, strict=True))
            | dict(
                angle_gain=da,
                return_gain=dr,
                peak_gain=dp,
                xy_gain=dx,
                tilt_gain=dt,
                angle=int(da > DRIFT),
                better_return=int(dr > DRIFT),
                joint=int(ok),
                strict=int(ok and min(dp, dx, dt) >= -DRIFT),
            )
        )
    return out


def summarize(a):
    out = {}
    for keyname in CAT:
        v = [r for r in a if int(r[keyname])]

        def count(t):
            return len({r["case"] for r in v if float(r["angle_gain"]) >= t})

        out[keyname] = dict(
            actions=len(v),
            profiles=len({r["case"] for r in v}),
            floor_001=count(0.01),
            floor_005=count(0.05),
            floor_01=count(0.1),
        )
    return out


def candidates():
    v = rows(BASE / "objective/changes.csv")
    agg = aggregate([[r for r in v if r["mu"] == u] for u in SURFACES])
    keep = {signed(r) for r in agg if r["joint"]}
    check(len(agg) == 6000 and len(keep) == 622, "nominal condition")
    by = defaultdict(dict)
    for label in CONDITIONS[1:]:
        for d in rows(BASE / f"timing_pairs/{label}.csv"):
            k = key(d, "case mode window mu")
            check(
                k not in by[label] and label == d["label"] and not int(d["issue"]),
                "timing flags",
            )
            by[label][k] = d
        for x in tuple(keep):
            i, m, b, s = x
            sign = "plus" if s == "1" else "minus"
            for mu in SURFACES:
                r = by[label][i, m, b, mu]
                v0, v1, g = finite(r, "reference " + sign + "_final goal")
                if abs(v0 - g) - abs(v1 - g) <= DRIFT:
                    keep.discard(x)
                    break
        if label == CONDITIONS[-2]:
            one_ms = set(keep)
    return by, one_ms, set(keep)


def eligible():
    by, one_ms, all_ms = candidates()
    ref = {key(v, "case mu"): v for v in rows(BASE / "preflight/mid.csv")}
    plan = {}
    for label in CONDITIONS[1:]:
        tasks = defaultdict(list)
        active = all_ms if label == CONDITIONS[-1] else one_ms
        for i, m, b, s in sorted(active):
            for mu in SURFACES:
                row = by[label][i, m, b, mu]
                tasks[i, mu].append(
                    (
                        m,
                        b,
                        int(s),
                        float(row["plus_final" if s == "1" else "minus_final"]),
                    )
                )
        mid = {key(v, "case mu"): v for v in rows(BASE / f"delays/mid_{label}.csv")}
        plan[label] = [
            (label, mid[z], float(ref[z]["total"]), v) for z, v in tasks.items()
        ]
    return plan


def recovery(job):
    label, mid, original, targets = job
    i = int(mid["case"])
    mu = float(mid["mu"])
    c = contract.PLAN[i]
    seq = contract.shape(contract.source(c))
    w = contract.design.cd.physical(World(delays_ms=delays(label)), mu)
    w.controller = Overlay(w.joint_range, enabled=True)
    w.reset()
    for _ in range(65):
        w.step(contract.design.ZERO, "stand")
    for z in seq[:-93]:
        u = w.step((0.0, 0.0, z))
        check(
            not w.saturation.any()
            and max(abs(u[12:, 1])) < 15
            and max(abs(w.controller.pre)) < 15,
            "prefix",
        )

    def play(m, b, s, p):
        return dict(
            label=label,
            case=i,
            mu=mu,
            mode=m,
            window=b,
            sign=s,
            **run_motion(w, seq[-93:], p),
        )

    zero = play("none", "none", 0, np.zeros((18, 16)))
    close(zero["total"] - original, float(mid["delta_cost"]), "timing cost")
    close(zero["final"] - zero["goal"], float(mid["angle_deg"]), "baseline angle")
    plans = patterns.schedules(np.sign(c["rate"]))
    out = [zero]
    for m, b, s, expected in targets:
        r = play(m, b, s, plans[m, b, s])
        close(r["final"], expected, "signed delay replay")
        out.append(r)
    return out


def run(path, count):
    tasks = eligible()
    path.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(count) as pool:
        for lab, jobs in tasks.items():
            data = []
            for pack in pool.map(recovery, jobs):
                data.extend(pack)
            tl.table(path / (lab + ".csv"), data)
            print(
                lab,
                len(jobs),
                len(data) - len(jobs),
                "flags",
                sum(a["issue"] for a in data),
                flush=True,
            )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
