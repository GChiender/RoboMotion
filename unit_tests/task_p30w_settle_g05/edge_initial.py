"""Offline pre-onset controls. Only zero and rolling receive the same recorded MIT."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import numpy as np
import mujoco as mj
import edge_model as em
from edge_model import (
    BASE,
    MS,
    STEP,
    N,
    jr,
    check,
    compare_saved,
    load_trace,
    tl,
    delays,
)
from brake_native import rep, past_indices
from translational import estimate

DEST = BASE / "edge_initial"
MODES = ("zero", "rolling", "hold")
CONTACT = [
    int(getattr(mj.mjtConstraint, "mjCNSTR_CONTACT_" + v))
    for v in ("FRICTIONLESS", "PYRAMIDAL", "ELLIPTIC")
]


def scheme(src, k, mode):
    check(k in em.cases() and mode in MODES, "mode")
    raw, inputs, _ = src
    name, mu, queue, lag = k
    _, t, req = inputs[name]
    event = req["changes"][0]["send_ns"]
    tx = raw["target_board_ns"]
    lo, hi = tx.searchsorted([event - jr.BASELINE_NS, event])
    check(lo > 0 and tx[hi] == event and jr.BASELINE_NS == 30 * MS, "event not aligned")
    h = raw["target"][lo - 1 : hi + 1, :, :6]
    switches = (np.diff(h, axis=0) != 0).any(axis=2)
    counts = switches[:-1].sum(axis=0)
    check(
        switches[-1].all() and not counts[12:].any() and np.min(counts[:12]) > 0,
        "unmatched prehistory",
    )
    n = lag * MS // STEP
    ix = past_indices(tx, t - lag * MS, n + N, delays(queue))
    used = ix.copy()
    if mode == "hold":
        q = used[:, :12]
        q[(q >= lo) & (q < hi)] = lo - 1
    u = raw["target"][used, np.arange(16), :6]
    return (
        u,
        ix,
        n,
        event,
        dict(
            same_tick=int(switches[-1].sum()),
            changed_wheels=int(counts[12:].sum()),
            min_leg_changes=int(counts[:12].min()),
            max_leg_changes=int(counts[:12].max()),
        ),
    )


def torques(world):
    m, d = world.model, world.data
    ids = world.vi[12:]
    all_tau = np.zeros(m.nv)
    contact_tau = np.zeros_like(all_tau)
    if d.nefc:
        mj.mj_mulJacTVec(m, d, all_tau, d.efc_force)
        check(np.max(np.abs(d.qfrc_constraint - all_tau)) < 1e-8, "constraint mismatch")
        rates = np.where(np.isin(d.efc_type, CONTACT), d.efc_force, 0.0)
        mj.mj_mulJacTVec(m, d, contact_tau, rates)
    else:
        check(not d.qfrc_constraint.any(), "missing constraints")
    return np.stack(
        (d.qfrc_actuator[ids], contact_tau[ids], all_tau[ids] - contact_tau[ids]),
        axis=1,
    )


def simulate(src, k, mode):
    raw, inputs, _ = src
    name, mu, queue, lag = k
    t = inputs[name][1]
    u, ix, n, event, _ = scheme(src, k, mode)
    init, v, meta = estimate(raw, t - lag * MS)
    w = rep.cd.physical(
        rep.World(controller=rep.Controller(), delays_ms=delays(queue)), mu, 100
    )
    w.reset(**init)
    check(not w.data.qvel[:3].any(), "initial speed")
    if mode == "rolling":
        w.data.qvel[:2] = v
    rep.checksteps(w, u)
    pre = np.zeros(16, dtype=int)
    for command in u[:n]:
        pre += rep.advance(w, command)[0]
    initial = np.r_[w.data.qpos, w.data.qvel]
    pose = np.empty((N + 1, 35))
    clipped = np.zeros((N, 16), dtype=bool)
    stamps = t + np.arange(N + 1, dtype=np.int64) * STEP
    start, end = stamps.searchsorted([event - jr.BASELINE_NS, event])
    forces = np.empty((end - start, 4, 3))
    d = w.data
    for j in range(N + 1):
        pose[j, :16] = d.qpos[w.qi]
        pose[j, 16:32] = d.qvel[w.vi]
        pose[j, 32:] = d.qvel[3:6]
        if j < N:
            clipped[j] = rep.advance(w, u[j + n])[0]
            if start <= j < end:
                forces[j - start] = torques(w)
    check(not any(v.number for v in d.warning), "physics warning")
    return dict(
        t_ns=stamps,
        pose=pose,
        applied=u[n:],
        saturated=clipped,
        pre=pre,
        initial=initial,
        applied_sha=np.array(sha256(u.tobytes()).hexdigest()),
        idx_sha=np.array(sha256(ix.tobytes()).hexdigest()),
        tau=forces,
    )


def stats(x):
    check(
        x.ndim == 2 and x.shape[1] == 2 and len(x) >= 6 and np.isfinite(x).all(),
        "pre window",
    )
    b = x.copy()
    b[:, 0] = np.unwrap(b[:, 0])
    c = np.median(b, axis=0)
    floor = np.maximum(jr.FLOOR, 6 * 1.4826 * np.median(abs(b - c), axis=0))
    high = abs(b[:, 1]) > floor[1]
    m = len(b) // 2
    drift = np.median(b[m:, 0]) - np.median(b[:m, 0])
    return dict(
        peak=float(max(abs(b[:, 1]))),
        moving=int(np.any(high[:-1] & high[1:])),
        drift_rad=float(drift),
        dq_floor=float(floor[1]),
        dq_center=float(c[1]),
    )


def diagnosis(one, two):
    valid = ("inside", "outside", "overlap")
    return {
        (True, True): "both",
        (True, False): "lost",
        (False, True): "gained",
        (False, False): "neither",
    }[(one in valid, two in valid)]


def readback(src, k, traces):
    raw, inputs, _ = src
    name, mu, queue, lag = k
    w, t, req = inputs[name]
    old = load_trace(em.filename(k))
    check(set(traces) == set(MODES), "missing branch")
    for key, value in old.items():
        check(
            np.array_equal(traces["zero"][key], value), "original reconstruction " + key
        )
    reference = em.measure(src, k, old)
    rolling = em.measure(src, k, traces["rolling"])
    _, v, origin = estimate(raw, t - lag * MS)
    for mode, z in traces.items():
        u, ix, n, event, meta = scheme(src, k, mode)
        check(
            np.array_equal(z["applied"], u[n:])
            and str(z["applied_sha"]) == sha256(u.tobytes()).hexdigest()
            and str(z["idx_sha"]) == str(old["idx_sha"]),
            "applied MIT",
        )
        check(
            np.array_equal(z["t_ns"], old["t_ns"])
            and z["pose"].shape == old["pose"].shape
            and np.isfinite(z["pose"]).all()
            and z["tau"].shape == (60, 4, 3)
            and np.isfinite(z["tau"]).all(),
            "history",
        )
        if mode == "hold":
            delta = (u[n:] != old["applied"]).any(axis=2)
            tx = raw["target_board_ns"][ix[n:]]
            check(
                np.all(delta[:, :12].any(axis=0))
                and not delta[:, 12:].any()
                and np.all((tx[delta] >= event - jr.BASELINE_NS) & (tx[delta] < event)),
                "off schedule",
            )
            first = int(np.nonzero(delta)[0][0])
            check(
                np.array_equal(z["initial"], old["initial"])
                and np.array_equal(z["pose"][: first + 1], old["pose"][: first + 1]),
                "change before receipt",
            )
        if mode == "rolling" and n == 0:
            base = old["initial"].copy()
            check(len(base) == 45 and not base[23:25].any(), "state size")
            base[23:25] = v
            check(np.array_equal(base, z["initial"]), "velocity change")
    examples = mu == 0.7 and queue == "nominal" and lag == 0
    records = []
    timeline = []
    for pair, alternate in zip(reference, rolling, strict=True):
        joint = pair["joint"]
        check(
            joint == alternate["joint"]
            and pair["command_sha"] == alternate["command_sha"],
            "different input",
        )
        a = list(w["joint_names"]).index(joint)
        b = list(raw["joint_names"]).index(joint)
        st, y, blocks, _ = jr._feedback(w, a)
        samples = (st >= event - jr.BASELINE_NS) & (st < event)
        near = (st >= event - jr.BASELINE_NS) & (st <= event + 24 * MS)
        check(
            12 <= samples.sum() <= 17
            and b >= 12
            and any(
                st[x] <= event - jr.BASELINE_NS and st[o - 1] >= event + 24 * MS
                for x, o in blocks
            ),
            "invalid joint feedback",
        )
        obj = {
            f: pair[f]
            for f in (*em.KEYS, "joint", "screen", "model_status", "model_channel")
        }
        obj.update(
            **meta,
            samples=int(samples.sum()),
            rolling_speed=float(np.linalg.norm(v)),
            lowest=origin["lowest"],
            rolling_screen=alternate["screen"],
            rolling_status=alternate["model_status"],
            pair_transition=diagnosis(pair["screen"], alternate["screen"]),
        )
        series = {"real": y}
        for mode, z in traces.items():
            q, dq = z["pose"][:, b], z["pose"][:, 16 + b]
            series[mode] = np.stack(
                [np.interp(st - t, z["t_ns"] - t, s) for s in (np.unwrap(q), dq)],
                axis=1,
            )
            tau = z["tau"][:, b - 12, :]
            obj[mode + "_rms"] = float(
                np.sqrt(np.mean((y[samples, 1] - series[mode][samples, 1]) ** 2))
            )
            obj[mode + "_actuator_nm"] = float(np.mean(tau[:, 0]))
            obj[mode + "_contact_nm"] = float(np.mean(tau[:, 1]))
            obj[mode + "_other_peak_nm"] = float(abs(tau[:, 2]).max())
            obj[mode + "_clips"] = int(z["pre"].sum() + z["saturated"].sum())
        for key, signal in series.items():
            obj.update(
                {key + "_" + f: value for f, value in stats(signal[samples]).items()}
            )
        records.append(obj)
        if examples:
            for i in np.flatnonzero(near):
                timeline.append(
                    dict(
                        name=name,
                        joint=joint,
                        ms=float(st[i] - event) / MS,
                        **{
                            key: float(value[i, 1])
                            if key != "hold" or st[i] < event
                            else ""
                            for key, value in series.items()
                        },
                    )
                )
    return records, rolling, timeline


def path(k, mode):
    return DEST / ("_".join(map(str, (*k, mode))) + ".npz")


def summary(a):
    out = []
    for name in ("all", "D02", "D05", "preexisting_motion"):
        group = [r for r in a if name in ("all", r["name"], r["model_status"])]
        transitions = Counter(r["pair_transition"] for r in group)
        for mode in MODES:
            rms = np.array([r[mode + "_rms"] for r in group])
            orig = np.array([r["zero_rms"] for r in group])
            out.append(
                dict(
                    group=name,
                    mode=mode,
                    n=len(group),
                    rmse_mean=float(rms.mean()),
                    rmse_max=float(rms.max()),
                    improved=int((rms < orig - 1e-10).sum()),
                    worse=int((rms > orig + 1e-10).sum()),
                    moving=sum(r[mode + "_moving"] for r in group),
                    clips=sum(r[mode + "_clips"] > 0 for r in group),
                    other_max_nm=max(r[mode + "_other_peak_nm"] for r in group),
                    **{
                        f: transitions[f] if mode == "rolling" else ""
                        for f in ("both", "gained", "lost", "neither")
                    },
                )
            )
    return out


def review(write=False):
    src = em.source()
    if write:
        DEST.mkdir(exist_ok=False)
    a, b, c = [], [], []
    for k in em.cases():
        if write:
            models = {mode: simulate(src, k, mode) for mode in MODES}
            readback(src, k, models)
            for mode, model in models.items():
                with path(k, mode).open("xb") as f:
                    np.savez_compressed(f, **model)
        z = {mode: load_trace(path(k, mode)) for mode in MODES}
        m, r, y = readback(src, k, z)
        a.extend(m)
        b.extend(r)
        c.extend(y)
    check(
        len(a) == len(b) == 288
        and {path(k, m) for k in em.cases() for m in MODES} == set(DEST.glob("*.npz")),
        "coverage",
    )
    s = summary(a)
    standard = [
        r for r in a if r["mu"] == 0.7 and r["queue"] == "nominal" and r["pre_ms"] == 0
    ]
    check(len(standard) == 6, "standards")
    alt = em.counts(b)
    for f, data in (
        ("pre", a),
        ("rolling", b),
        ("trace", c),
        ("standard", standard),
        ("summary", s),
        ("rolling_summary", alt),
    ):
        dest = DEST / (f + ".csv")
        if write:
            tl.table(dest, data)
        compare_saved(dest, data)
    return dict(baseline=s, rolling=alt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--write", action="store_true")
    res = review(p.parse_args().write)
    print(json.dumps(res["baseline"][:3]))
