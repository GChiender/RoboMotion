"""Audit five time-resolved terms in yaw, in an isolated floating-base simulator."""

import sys
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from pathlib import Path
from itertools import product

import numpy as np
import mujoco as mj
import timeline as tl
import restart_map as r
import contact_diag as cd
import input_replay as ir


def integrate(f, dt):
    return dt * 0.5 * np.sum(f[1:] + f[:-1], axis=0)


def integral(moment, inertia, dt):
    return integrate(np.r_[0.0, np.cumsum(moment) * dt] / inertia, dt)


def moment(m, d, v):
    mat = np.empty((3, m.nv))
    mj.mj_angmomMat(m, d, mat, 1)
    z = mat[2]
    vertical = d.xmat[1, 6:9]
    inertia = z[3:6] @ vertical
    geom = d.xipos[1:, :2] - d.subtree_com[1, :2]
    check = np.sum(m.body_mass[1:] * (geom**2).sum(axis=1)) + np.sum(
        m.body_inertia[1:] * d.ximat[1:, 6:9] ** 2
    )
    tl.need(
        inertia > 0 and abs(inertia - check) < 1e-10 and abs(z[:3]).max() < 1e-10,
        "inertia",
    )
    heading = (vertical[1:] @ v[4:6]) / (1 - vertical[0] ** 2)
    return (
        z @ v,
        inertia,
        heading,
        z[3:6] @ v[3:6] - inertia * heading,
        z[6:] @ v[6:],
        inertia - check,
    )


def endpoint(m, d):
    z = copy(d)
    mj.mj_forward(m, z)
    mj.mj_subtreeVel(m, z)
    out = moment(m, z, z.qvel)
    tl.need(abs(out[0] - z.subtree_angmom[1, 2]) < 1e-10, "angular momentum")
    return out


def budget(a, trace, deg):
    dt = cd.TICK
    h, inertia, rate, other, internal, err = np.asarray(a).T
    tl.need(len(h) == len(trace) + 1, "wrong interval")
    M = trace[:, :, 4:6].sum(axis=1)
    residual = h - h[0] - np.r_[0.0, np.cumsum(M.sum(axis=1)) * dt]
    comp = dict(
        initial_deg=np.degrees(h[0] * integrate(1 / inertia, dt)),
        rolling_deg=np.degrees(integral(M[:, 0], inertia, dt)),
        side_deg=np.degrees(integral(M[:, 1], inertia, dt)),
        roll_pitch_deg=np.degrees(integrate(-other / inertia, dt)),
        joints_deg=np.degrees(integrate(-internal / inertia, dt)),
    )
    balance = deg - sum(comp.values())
    orient = deg - np.degrees(integrate(rate, dt))
    tl.need(
        abs(balance - orient - np.degrees(integrate(residual / inertia, dt))) < 1e-9,
        "term decomposition",
    )
    return dict(
        delta_deg=deg,
        **comp,
        balance_deg=balance,
        integration_deg=orient,
        peak_dL_residual=max(abs(residual)),
        initial_L=h[0],
        final_L=h[-1],
        I_start=inertia[0],
        I_min=min(inertia),
        I_max=max(inertia),
        peak_I_discrepancy=max(abs(err)),
    )


def analytical(c, w, path):
    rows = []
    for key in ir.VARIANTS:
        with np.load(path / f"{c.tag}_same_{key}_0_7_100.npz", allow_pickle=False) as z:
            sim = deepcopy(w)
            a = []
            for u in z["u"]:
                pre = sim.data.qvel.copy()
                ir.advance(sim, u)
                a.append(moment(sim.model, sim.data, pre))
            a.append(endpoint(sim.model, sim.data))
            np.testing.assert_array_equal(sim.data.qvel[sim.vi], z["pose"][-1, 16:32])
            angle = z["yaw"][-1]
            trace = z["contact"]
            rows.append(dict(event=c.tag, key=key, **budget(a, trace, angle)))
    return rows


def repeats(job):
    amp, sign, n = job
    world = r.warm(r.settling.Controller)
    for u in [amp] * n + [0.0] * 74:
        world.step((0.0, 0.0, u))
    out = []
    for mode in ("keep", "forget"):
        w = r.fork(world, mode)
        for _ in range(150):
            w.step((0.0, 0.0, amp * sign))
        begin = r.yaw(w.data)
        acc = cd.Interval(w, 0.7)
        prev = w.data.qvel.copy()
        series = []

        def callback(m, d):
            series.append(moment(m, d, prev))
            acc.add(m, d, prev)
            prev[:] = d.qvel

        w.contact_callback = callback
        for _ in range(30):
            w.step(r.ZERO, "stand")
        _, _, trace = acc.finish(w)
        delta = np.degrees(np.unwrap([begin, r.yaw(w.data)])[1] - begin)
        series.append(endpoint(w.model, w.data))
        out.append(
            dict(w=amp, sign=sign, n=n, branch=mode, **budget(series, trace, delta))
        )
    return out


def main(dst, workers):
    raw, cs = tl.load()
    states, _ = ir.nominal(cs)
    jobs = list(product((-1.3, 1.3), (-1, 1), range(151, 174)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fh = [
            pool.submit(analytical, c, states[c.tag], dst / "contact/raw") for c in cs
        ]
        rr = list(pool.map(repeats, jobs))
        hist = [row for f in fh for row in f.result()]
    fields = "delta_deg initial_deg rolling_deg side_deg roll_pitch_deg joints_deg balance_deg".split()
    rows = []
    with np.load(dst / "restart.npz", allow_pickle=False) as full:
        angles = full["deg"]
        tl.need(list(full["order"][:2]) == ["keep74", "forget74"], "order")
        np.testing.assert_array_equal(full["trials"], np.asarray(jobs))
        for i, (k, f) in enumerate(rr):
            for j, case in enumerate((k, f)):
                tl.need(
                    abs(angles[i, j, 180] - angles[i, j, 150] - case["delta_deg"])
                    < 1e-10,
                    "wrong angle",
                )
            rows.append(
                dict(
                    w=k["w"],
                    sign=k["sign"],
                    n=k["n"],
                    **{label: f[label] - k[label] for label in fields},
                )
            )
    all_trials = [m for pair in rr for m in pair]
    tl.table(dst / "重启角度分解.csv", all_trials)
    tl.table(dst / "重启角度分解差值.csv", rows)
    tl.table(dst / "松杆角度分解.csv", hist)
    tl.dump(
        dst / "angle.json",
        dict(
            n=len(hist) + len(all_trials),
            error={
                k: max(abs(r[k]) for r in hist + all_trials)
                for k in [
                    "balance_deg",
                    "integration_deg",
                    "peak_I_discrepancy",
                    "peak_dL_residual",
                ]
            },
            components={k: r.describe([d[k] for d in rows]) for k in fields},
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
