"""Boundary checks only. Run V0.3.7 with different representations of one request."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import csv
import sys

import numpy as np
from core_v03.controller import MID
import design_check as design
import timeline as tl

MODES = ("nominal", "below", "above", "float32", "last_down", "last_up")


def plan(c):
    return design.plan(c["rate"], c["history"], c["gap"], c["n"])


def encode(v, mode, e=None):
    if mode not in MODES:
        raise ValueError("unknown encoding")
    x = np.asarray(v, dtype=float).copy()
    if mode == "nominal":
        return x
    if mode == "float32":
        return x.astype("f").astype(float)
    mask = abs(x) == MID
    if mode.startswith("last"):
        tl.need(
            e is not None and 1 <= e < len(x) and mask[e - 1] and abs(x[e]) < MID,
            "not a plateau end",
        )
        mask &= np.arange(len(v)) == e - 1
    x[mask] = np.copysign(
        np.nextafter(MID, np.inf if mode in ("above", "last_up") else 0.0), x[mask]
    )
    return x


def prime(v, e, mu):
    w = design.cd.physical(design.World(controller=design.Controller()), mu)
    for _ in range(65):
        w.step(design.ZERO, "stand")
    limit = 0
    h = design.History()
    for i, z in enumerate(v[: e - 1]):
        cmd = (0.0, 0.0, z)
        if i >= e - 5:
            h.observe(w, cmd)
        out = w.step(cmd)
        limit += int((abs(out[12:, 1]) >= 15).sum())
    tl.need(w.tick == (65 + e - 1) * 40, "warm length")
    return w, h, limit


def coast(pack, v, e):
    w, h, limit = pack
    ctrl = w.controller
    y, mit, inp, have, anchors, scaled = [], [], [], [], [], []
    for k in range(e - 1, len(v)):
        cmd = (0.0, 0.0, v[k])
        obs = h.observe(w, cmd)
        ang = 2 * np.pi * np.array([ctrl.angle, ctrl.offset])
        inp.append(np.r_[obs, np.sin(ang), np.cos(ang)].astype("f"))
        y.append(design.yaw(w.data))
        out = w.step(cmd)
        limit += int((abs(out[12:, 1]) >= 15).sum())
        mit.append(np.r_[out[:12, 0], out[12:, 1]])
        have.append(ctrl.velocity[2])
        anchors.append(ctrl.anchor)
        scaled.append(ctrl.scale)
    d = np.degrees(np.unwrap(y[1:]) - y[1])
    area = np.degrees(0.02 * sum(have[1:]))
    val = np.median(d[-25:])
    obs = np.array(inp)
    tl.need(len(d) == 93 and np.isfinite(obs).all() and obs.shape == (94, 269), "coast")
    norm, speed = [np.linalg.norm(a) for a in np.split(w.data.qvel[:6], 2)]
    active = sum(
        design.falling([0, 0, a], [0, 0, b])
        for a, b in zip(v[e - 1 : -1], v[e:], strict=True)
    )
    row = dict(
        outcome="complete",
        active=active,
        plateau=have[0],
        anchor=anchors[1],
        scaled=sum(k < 1.0 for k in scaled[1:]),
        minimum_scale=min(scaled[1:]),
        clips=w.saturation.sum(),
        limits=limit,
        stop=int(norm >= 0.03 or speed >= 0.06),
        final_deg=val,
        area_deg=area,
        error_deg=val - area,
        peak_return_deg=max(np.sign(area) * d) - np.sign(area) * val,
    )
    return row, obs, np.array(mit)


def case(job):
    i, c, mu = job
    nominal, e, _ = plan(c)
    fixed = prime(nominal, e, mu)
    rows = []
    for mode in MODES:
        v = encode(nominal, mode, e)
        same = np.array_equal(nominal.astype("f"), v.astype("f"))
        try:
            pack = (
                deepcopy(fixed)
                if mode in ("nominal", "last_down", "last_up")
                else prime(v, e, mu)
            )
            row, obs, mit = coast(pack, v, e)
        except ValueError as exc:
            if mode == "nominal" or str(exc) != "invalid mode or request":
                raise
            rows.append(
                dict(
                    case=i,
                    **c,
                    mu=mu,
                    encoding=mode,
                    outcome="rejected",
                    same_float_commands=int(same),
                )
            )
            continue
        if mode == "nominal":
            base, old, old_u = row, obs, mit
        delta = abs(mit - old_u)
        rows.append(
            dict(
                case=i,
                **c,
                mu=mu,
                encoding=mode,
                **row,
                same_float_commands=int(same),
                common_last_observation=int(np.array_equal(obs[0], old[0])),
                common_first_observation=int(np.array_equal(obs[1], old[1])),
                first_max_leg_rad=delta[1, :12].max(),
                first_max_wheel_rad_s=delta[1, 12:].max(),
                max_leg_rad=delta[1:, :12].max(),
                max_wheel_rad_s=delta[1:, 12:].max(),
                delta_deg=row["final_deg"] - base["final_deg"],
            )
        )
    return rows


def run(out, workers):
    with (out.parent / "plan/解析预检.csv").open(encoding="utf-8-sig") as f:
        expected = list(csv.DictReader(f))
    jobs = [(j, c, mu) for j, c in enumerate(design.design()) for mu in design.SURFACES]
    tl.need(len(expected) == len(jobs) == 600, "preview size")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group, ref in zip(pool.map(case, jobs), expected, strict=True):
            row = group[0]
            for field in ("area_deg", "final_deg", "error_deg", "peak_return_deg"):
                tl.need(
                    abs(float(ref[field]) - row[field]) < 1e-10, "baseline " + field
                )
            tl.need(
                not row["clips"] + row["limits"] + row["stop"] and row["active"] == 18,
                "baseline status",
            )
            rows.extend(group)
    summary = []
    for mode in MODES:
        for mu in (*design.SURFACES, 0):
            group = [
                r for r in rows if r["encoding"] == mode and (not mu or r["mu"] == mu)
            ]
            ok = [r for r in group if r["outcome"] == "complete"]
            deltas = np.abs([r["delta_deg"] for r in ok])
            summary.append(
                dict(
                    encoding=mode,
                    mu=mu,
                    n=len(group),
                    complete=len(ok),
                    anchor=sum(r["anchor"] > 0 for r in ok),
                    unsafe=sum((r["clips"] + r["limits"] + r["stop"]) > 0 for r in ok),
                    **{
                        k: sum(r[k] for r in ok)
                        for k in (
                            "same_float_commands",
                            "common_last_observation",
                            "common_first_observation",
                        )
                    },
                    mean_absolute_change=np.mean(deltas) if ok else None,
                    max_absolute_change=max(deltas, default=None),
                    mae=np.mean([abs(r["error_deg"]) for r in ok]) if ok else None,
                    worst=max((abs(r["error_deg"]) for r in ok), default=None),
                )
            )
    tl.table(out / "制动阈值.csv", rows)
    tl.table(out / "表示分组.csv", summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
