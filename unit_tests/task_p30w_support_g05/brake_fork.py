"""Pair braking laws from identical incoming physical states. No prior fits."""

import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
import numpy as np
from support_runs import tl, World, Candidate, CONFIG, ZERO, cd, real, simulate, MU
import design_check as design


def fork(job):
    ref, mu, tag = job
    group = CASES[:1] if tag == "D02" else CASES[1:]
    w = cd.physical(World(controller=Candidate(**CONFIG[ref])), mu)
    d = group[0].d
    w.reset(**real.observed_initial(d))
    rows = []
    path = (
        SOURCE
        / {"base": "result", "tail": "second", "carrier": "carrier"}[ref]
        / f"{tag}_{mu}_{ref}.npz"
    )
    with np.load(path, allow_pickle=False) as z:
        j = 0
        for a in group:
            t = a.off
            hits = np.flatnonzero(z["anchor"][a.on : a.end])
            if len(hits) == 0:
                tl.need(
                    ref == "base" and a.tag == "D07" and mu == 0.9, "no braking state"
                )
                continue
            k = min(t, int(hits[0] + a.on))
            while j < k:
                w.step(d["u"][j])
                j += 1
            np.testing.assert_array_equal(w.data.qpos, z["pos"][k])
            tl.need(w.controller.anchor == 0, "already braking")
            for brake in ("stock", "ramp", "early", "mature"):
                b = deepcopy(w)
                b.controller.brake = brake
                outcome, v = simulate(b, d["u"][k : a.end], mu)
                if brake == w.controller.brake:
                    for key in ("mit", "pos", "vel", "clips"):
                        np.testing.assert_array_equal(v[key], z[key][k : a.end])
                tl.need(outcome == "complete", "failed local window")
                delta = np.degrees(np.unwrap(v["yaw"]) - v["yaw"][t - k]) - (
                    a.y[k : a.end] - a.y[t]
                )
                e = t - k
                rows.append(
                    dict(
                        ref=ref,
                        mu=mu,
                        event=a.tag,
                        source=a.status,
                        branch=brake,
                        fork_ms=(k - t) * 20,
                        trigger_ms=(a.on + hits[0] - t) * 20,
                        board_ns=d["board_ns"][k],
                        error_360=delta[e + 18],
                        error_600=delta[e + 30],
                        last25_median=np.median(delta[-25:]),
                        clips=v["clips"].sum(),
                        touch=(abs(v["mit"][:, 12:, 1]) >= 15).sum(),
                    )
                )
    return rows


def mids(job):
    name, mu, rate, (history, gap) = job
    v, e, _ = design.plan(rate, history, gap, 150)
    w = cd.physical(World(controller=Candidate(**CONFIG[name])), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    for z in v[: e - 1]:
        w.step((0.0, 0.0, z))
    rows = []
    tl.need(v[e - 1] == rate, "plateau")
    for mode, last in [
        ("nominal", rate),
        ("down", np.nextafter(rate, 0.0)),
        ("up", np.nextafter(rate, 2 * rate)),
        ("f32", float(np.float32(rate))),
    ]:
        b = deepcopy(w)
        cmd = np.zeros((94, 3))
        cmd[:, 2] = v[e - 1 :]
        cmd[0, 2] = last
        status, d = simulate(b, cmd, mu)
        tl.need(status == "complete", "precision mismatch")
        y = np.rad2deg(np.unwrap(d["yaw"]) - d["yaw"][1])
        end = np.median(y[-25:])
        if mode == "nominal":
            base = end
            orig = d["mit"]
        rows.append(
            dict(
                branch=name,
                mu=mu,
                rate=rate,
                history=history,
                gap=gap,
                mode=mode,
                last=last,
                min_scale=min(d["scale"]),
                guard=int(any(d["guard"])),
                clips=b.saturation.sum(),
                touch=(abs(d["mit"][:, 12:, 1]) >= 15).sum(),
                delta_leg=max(abs(d["mit"][:, :12, 0] - orig[:, :12, 0]).flat),
                delta_wheel=max(abs(d["mit"][:, 12:, 1] - orig[:, 12:, 1]).flat),
                final_deg=end,
                delta_deg=end - base,
                stop_ok=int(
                    np.linalg.norm(b.data.qvel[:3]) < 0.03
                    and np.linalg.norm(b.data.qvel[3:6]) < 0.06
                ),
            )
        )
    return rows


if __name__ == "__main__":
    _, CASES = tl.load()
    out = Path(sys.argv[1])
    SOURCE = out.parent if out.name == "carrier_scan" else out
    names = sys.argv[2:] or ["base", "tail"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for func, jobs in [
            (fork, product(names, MU, ("D02", "D04"))),
            (mids, product(names, MU, design.RATES, design.HIST)),
        ]:
            rows = [r for group in pool.map(func, jobs) for r in group]
            tl.table(out / (func.__name__ + ".csv"), rows)
            print(func.__name__, len(rows), flush=True)
