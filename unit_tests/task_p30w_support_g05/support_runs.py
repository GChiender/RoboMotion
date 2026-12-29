"""Closed-loop runs on recorded commands and the frozen synthetic stress set."""

import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import mujoco as mj
from core_v01.world import World
from core_v01 import real
import timeline as tl
import contact_diag as cd
from restart_map import yaw, ZERO
from floor_probe import synthetic
from phase_support import Candidate, CONFIG

MU = (0.9, 0.7, 0.5)
HERE = Path(__file__).resolve().parent


def simulate(w, cmd, mu, measure=False, stand_from=None):
    ctrl = w.controller
    records = []
    mapping = cd.map_geom(w.model)
    floor = w.model.geom("floor").id
    force = np.empty(6)
    status = "complete"

    def sample(m, d):
        for j in range(d.ncon):
            con = d.contact[j]
            if con.efc_address < 0:
                continue
            a, b = con.geom
            g = a if b == floor else b
            tl.need(
                floor in (a, b) and g in mapping and con.friction[0] == mu, "contact"
            )
            mj.mj_contactForce(m, d, j, force)
            normal[mapping[g][0]] += force[0] / 40.0

    if measure:
        w.contact_callback = sample
    for u in cmd:
        normal = np.zeros(4)
        sat = w.saturation.copy()
        state = (
            u,
            yaw(w.data),
            w.data.qpos.copy(),
            w.data.qvel[:6].copy(),
            w.data.qvel[w.vi],
            w.down.copy(),
            w.gyro.copy(),
        )
        try:
            out = w.step(
                u,
                "stand"
                if stand_from is not None and len(records) >= stand_from
                else "walk",
            )
        except ValueError as exc:
            if str(exc) == "invalid mode or request" and w.down[2] > -0.65:
                status = "attitude_reject"
            elif str(exc) in (
                "calf projection infeasible",
                "no feasible hip position during settling",
            ):
                status = "projection_reject"
            else:
                raise
            break
        records.append(
            (
                *state,
                out,
                w.saturation - sat,
                ctrl.pre.copy(),
                ctrl.bias,
                ctrl.drift.copy(),
                ctrl.angle,
                ctrl.offset,
                ctrl.guarding,
                ctrl.early_expiry,
                ctrl.reject_bias,
                ctrl.adjust_hip,
                ctrl.scale,
                ctrl.anchor,
                ctrl.quiet_frames,
                ctrl.velocity.copy(),
                normal,
            )
        )
    w.contact_callback = None
    keys = "cmd yaw pos vel dq down gyro mit clips pre bias drift angle offset guard early reject hip scale anchor quiet accepted load".split()
    data = dict(zip(keys, map(np.asarray, zip(*records, strict=True)), strict=True))
    data.update(
        last_pose=w.data.qpos.copy(),
        last_vel=w.data.qvel.copy(),
        last_down=w.down.copy(),
        last_saturation=w.saturation.copy(),
    )
    return status, data


def metrics(d, i, j):
    s = slice(i, j)
    xy = d["pos"][s, :2]
    valid = j <= len(d["pos"])
    tilts = d["down"][s, 2]
    if j >= len(d["pos"]):
        xy = np.vstack((xy, d["last_pose"][:2]))
        tilts = np.r_[tilts, d["last_down"][2]]
    else:
        xy = np.vstack((xy, d["pos"][j, :2]))
        tilts = np.r_[tilts, d["down"][j, 2]]
    sat = d["clips"][s]
    pre = abs(d["pre"][s]) >= 15
    post = abs(d["mit"][s, 12:, 1]) >= 15

    def when(a):
        k = np.flatnonzero(a.any(axis=1))
        return None if not len(k) else 20 * int(k[0])

    return dict(
        clips=sat.sum(),
        hips=sat[:, :4].sum(),
        thighs=sat[:, 4:8].sum(),
        calves=sat[:, 8:12].sum(),
        wheels=sat[:, 12:].sum(),
        pre=pre.sum(),
        touch=post.sum(),
        hidden=(pre & ~post).sum(),
        added=(post & ~pre).sum(),
        first_pre_ms=when(pre),
        first_touch_ms=when(post),
        first_clip_tick_ms=when(sat),
        peak_tilt_deg=np.rad2deg(np.arccos(np.clip(-max(tilts), -1, 1))),
        peak_xy_m=max(np.linalg.norm(xy - xy[0], axis=1)),
        drift_m=np.linalg.norm(xy[-1] - xy[0]) if valid else None,
    )


def one(job):
    name, mu, tag = job
    c = Candidate(**CONFIG[name])
    w = cd.physical(World(controller=c), mu)
    group = CASES[:1] if tag == "D02" else CASES[1:]
    d = group[0].d
    w.reset(**real.observed_initial(d))
    status, z = simulate(w, d["u"], mu, measure=True)
    n = len(z["pos"])
    if name == "base":
        with np.load(
            tl.ROOT / f"result/pd/{tag}_{mu}_100.npz", allow_pickle=False
        ) as f:
            for k in f.files:
                np.testing.assert_array_equal(z[k], f[k], err_msg=k)
    namepath = OUT / f"{tag}_{mu}_{name}.npz"
    np.savez_compressed(namepath, **z, board_ns=d["board_ns"][:n], all_commands=d["u"])
    y = np.rad2deg(np.unwrap(z["yaw"]))
    diff = (y - y[0]) - (group[0].y[:n] - group[0].y[0])
    rows = []
    for a in group:
        i, j, k = a.on, a.off, a.end
        if i >= n:
            raise RuntimeError("earlier refusal, cannot silently omit later cases")
        ok = k <= n
        r = dict(
            event=a.tag,
            source=a.status,
            mu=mu,
            branch=name,
            outcome="complete" if ok else status,
            ticks=min(n, k) - i,
            refusal_ms=None if ok else 20 * (n - i),
            offset_deg=z["offset"][i] * 360,
            **metrics(z, i, k),
        )
        for col in ("reject", "hip", "early"):
            r[col] = z[col][min(k, n) - 1] - z[col][i - 1]
        for width in [18, 30]:
            r[f"err{width * 20}"] = diff[j + width] - diff[j] if j + width < n else None
        r["tail_err"] = (
            (diff[k] if k < n else np.median(diff[-25:])) - diff[j] if ok else None
        )
        r["yaw_rmse"] = tl.rms(diff[i:k] - diff[i]) if ok else None
        r["stop_ok"] = (
            int(
                np.linalg.norm(w.data.qvel[:3]) < 0.03
                and np.linalg.norm(w.data.qvel[3:6]) < 0.06
            )
            if ok and k == len(d["u"])
            else None
        )
        rows.append(r)
    return rows


def stress(job):
    name, mu, rate, shape = job
    w = cd.physical(World(controller=Candidate(**CONFIG[name])), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    seq = synthetic(rate, shape)
    cmd = np.zeros((len(seq), 3))
    cmd[:, 2] = seq
    outcome, z = simulate(w, cmd, mu)
    n = len(z["yaw"])
    y = np.degrees(np.unwrap(z["yaw"]))
    complete = outcome == "complete"
    v, om = map(np.linalg.norm, np.split(w.data.qvel[:6], 2))
    np.savez_compressed(
        OUT / f"S_{mu}_{rate}_{shape}_{name}.npz",
        **{
            k: z[k]
            for k in "cmd yaw clips pre drift scale mit hip reject last_down last_vel pos offset".split()
        },
    )
    return dict(
        branch=name,
        mu=mu,
        rate=rate,
        shape=shape,
        ticks=n,
        outcome=outcome,
        **metrics(z, 0, len(cmd)),
        hip=z["hip"][-1],
        reject=z["reject"][-1],
        end_error_deg=np.median(y[-25:]) - y[0] - np.degrees(0.02 * sum(seq))
        if complete
        else None,
        stop_ok=int(v < 0.03 and om < 0.06) if complete else None,
    )


if __name__ == "__main__":
    OUT = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=False)
    _, CASES = tl.load()
    names = sys.argv[2:] or list(CONFIG)[:10]
    with ProcessPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(one, product(names, MU, ["D02", "D04"])))
        tl.table(OUT / "chains.csv", [r for group in records for r in group])
        print("recorded chains verified", len(records), flush=True)
        stress_names = sys.argv[2:] or ["base", "pair", "fix", "project"]
        results = list(
            pool.map(
                stress,
                product(
                    stress_names,
                    MU,
                    [-1.3, 1.3, -0.36, 0.36, -0.18, 0.18],
                    ["direct", "smooth"],
                ),
            )
        )
        tl.table(OUT / "stress.csv", results)
        print("synthetic", len(results))
