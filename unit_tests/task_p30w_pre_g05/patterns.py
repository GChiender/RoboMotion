"""Fixed coupled perturbations in the mid-rate simulator only, no policy."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

from core_v01.controller import FORE, SIDE
from affordance import Probe, SCALE
import mid_contract as contract
from mid_contract import design
import timeline as tl


def actions():
    wheel, hip, diag = np.zeros((3, 16))
    wheel[12:] = -SIDE
    hip[:4] = FORE
    diag[8:12] = FORE * SIDE
    diag[4:8] = -0.5 * diag[8:12]
    return dict(
        wheel=wheel,
        hip=hip,
        diagonal=diag,
        wheel_hip=wheel + hip,
        combined=wheel + hip + diag,
    )


def schedules(direction):
    out = {}
    for k, v in actions().items():
        for group, lo, hi in (("first", 0, 9), ("last", 9, 18), ("all", 0, 18)):
            for sign in (-1, 1):
                u = np.zeros((18, 16))
                u[lo:hi] = direction * sign * SCALE * v
                out[k, group, sign] = u
    return out


def reaches(z, p, goal):
    return (z - goal) * (p - goal) <= 0


def roll(start, v, actions):
    w = deepcopy(start)
    yaw = np.empty(len(v))
    base = w.data.qpos[:2].copy()
    excursion = limits = 0
    angle = -1.0
    for i, amp in enumerate(v):
        yaw[i] = design.yaw(w.data)
        if i < 18:
            tl.need(amp != 0.0, "zero in active window")
            w.controller.request(actions[i])
        out = w.step((0.0, 0.0, amp))
        if i >= 18:
            tl.need(amp == 0 and not w.controller.delta.any(), "leak into tail")
        angle = max(angle, float(w.gravity()[2]))
        limits += int((abs(out[12:, 1]) >= 15).sum())
        excursion = max(excursion, np.linalg.norm(w.data.qpos[:2] - base))
    final = np.degrees(np.median(np.unwrap(yaw)[-25:] - yaw[0]))
    speed, rate = [np.linalg.norm(u) for u in np.split(w.data.qvel[:6], 2)]
    return dict(
        final=final,
        tilt_deg=np.degrees(np.arccos(np.clip(-angle, -1.0, 1.0))),
        xy=excursion,
        clips=w.saturation.sum(),
        limits=limits,
        failed=int(speed >= 0.03 or rate >= 0.06),
    )


def case(job):
    ordinal, c, mu, expected = job
    v = contract.shape(contract.source(c))
    w = design.cd.physical(design.World(), mu)
    w.controller = Probe(w.joint_range, enabled=True)
    w.reset()
    for _ in range(65):
        w.step(design.ZERO, "stand")
    for rate in v[:-93]:
        u = w.step((0.0, 0.0, rate))
        tl.need(
            (abs(u[12:, 1]) < 15).all() and not w.saturation.any(), "unexpected prefix"
        )
    ok = roll(w, v[-93:], np.zeros((18, 16)))
    ref = ok["final"]
    goal = np.degrees(contract.REFERENCE) * np.sign(c["rate"])
    tl.need(
        abs(ref - expected) < 1e-10 and not (ok["clips"] + ok["limits"] + ok["failed"]),
        "zero",
    )
    rows = []
    tests = schedules(np.sign(c["rate"]))
    for (mode, group, d), values in tests.items():
        if d == 1:
            continue
        a = roll(w, v[-93:], values)
        b = roll(w, v[-93:], tests[mode, group, 1])
        rows.append(
            dict(
                case=ordinal,
                **c,
                mu=mu,
                mode=mode,
                window=group,
                reference=ref,
                goal=goal,
                half=(b["final"] - a["final"]) / 2,
                minus_shift=a["final"] - ref,
                plus_shift=b["final"] - ref,
                crossed=int(any(reaches(ref, x["final"], goal) for x in (a, b))),
                **{"minus_" + k: val for k, val in a.items()},
                **{"plus_" + k: val for k, val in b.items()},
            )
        )
    return rows


def run(out, workers):
    with (out.parent / "plan/解析预检.csv").open(encoding="utf-8-sig") as f:
        ref = list(csv.DictReader(f))
    jobs = []
    for j, c in enumerate(design.design()):
        for mu in design.SURFACES:
            z = ref[len(jobs)]
            tl.need(
                all(z[k] == str(v) for k, v in dict(**c, mu=mu).items()),
                "reference order",
            )
            jobs.append((j, c, mu, float(z["final_deg"])))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for done, block in enumerate(pool.map(case, jobs), 1):
            rows.extend(block)
            if done % 50 == 0:
                print(f"paired checks {done} / {len(jobs)}", flush=True)
    tl.need(len(rows) == 9000, "missing coupled comparison")
    summary = []
    for mu in design.SURFACES:
        for t, window in [
            *product(actions(), ("first", "last", "all")),
            ("any", "any"),
        ]:
            group = [
                z
                for z in rows
                if z["mu"] == mu
                and (t == "any" or (t == z["mode"] and window == z["window"]))
            ]
            half = np.abs([z["half"] for z in group])
            summary.append(
                dict(
                    mu=mu,
                    mode=t,
                    window=window,
                    pairs=len(group),
                    median_half=np.median(half),
                    peak_half=max(half),
                    cases_crossed=len({z["case"] for z in group if z["crossed"]}),
                    **{
                        k: sum(z[s + k] for z in group for s in ("minus_", "plus_"))
                        for k in ("clips", "limits", "failed")
                    },
                    **{
                        "peak_" + k: max(
                            z[s + k] for z in group for s in ("minus_", "plus_")
                        )
                        for k in ("tilt_deg", "xy")
                    },
                )
            )
    tl.table(out / "协同响应.csv", rows)
    tl.table(out / "协同分组.csv", summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
