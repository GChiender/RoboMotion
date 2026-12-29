"""Offline reference only. Integer command history, zero-residual parity, cost units."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import csv
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

import design_check as design
import representation as rep
import timeline as tl
from affordance import Probe, LIMIT
from core_v03.controller import MID

REFERENCE = 0.0648
KERNEL = np.convolve(np.ones(10), np.ones(10)) / 100.0
PLAN = tuple(design.design())


def source(c):
    tl.need(c in PLAN, "unlisted input")
    direction = int(np.sign(c["rate"]))
    raw = []
    if c["history"] != "none":
        earlier = direction if c["history"] == "same" else -direction
        raw.extend([earlier] * 250 + [0] * (18 + c["gap"]))
    return np.array(raw + [direction] * c["n"] + [0] * 93, dtype=np.int8)


def shape(signal):
    """Use the last 19 raw levels, never read a rounded observation as a target."""
    s = np.asarray(signal)
    tl.need(
        s.ndim == 1
        and len(s) > 0
        and s.dtype.kind == "i"
        and (s >= -1).all()
        and (s <= 1).all(),
        "raw code",
    )
    b = deque(maxlen=19)
    out = np.empty(len(s))
    samples = np.zeros(19)
    for i, level in enumerate(s):
        b.append(level)
        samples[: len(b)] = b
        out[i] = np.convolve(samples, KERNEL)[len(b) - 1] * MID
    return out


def require(c, signal, shadow):
    tl.need(np.array_equal(signal, source(c)), "missing or unexpected raw tick")
    y = shape(signal)
    z = np.asarray(shadow)
    tl.need(z.shape == y.shape and np.isfinite(z).all(), "missing or invalid shadow")
    e = len(y) - 93
    tl.need(
        any(np.array_equal(z, rep.encode(y, k, e)) for k in rep.MODES),
        "noncanonical copy",
    )
    return y


def angle_cost(tail, target):
    a = np.asarray(tail)
    tl.need(a.shape == (75,) and np.isfinite(a).all() and np.isfinite(target), "tail")
    return np.mean(((a - target) / REFERENCE) ** 2), (
        (np.median(a[-25:]) - target) / REFERENCE
    ) ** 2


def features(h, w, cmd):
    c = w.controller
    base = h.observe(w, cmd)
    theta = 2 * np.pi * np.array([c.angle, c.offset])
    slow = 2 * np.pi * c.slow_angle
    return np.r_[base, np.sin(theta), np.cos(theta), np.sin(slow), np.cos(slow)].astype(
        "f"
    )


def run_ref(seq, c, mu, probe):
    world = design.cd.physical(design.World(controller=design.Controller()), mu)
    if probe:
        world.controller = Probe(world.joint_range, enabled=True)
        world.reset()
    ctrl = world.controller
    hist = design.History()
    T = len(seq) + 65
    off = T - 93
    start = off - c["n"]
    trace = {
        "qpos": np.empty((T, len(world.data.qpos))),
        "qvel": np.empty((T, len(world.data.qvel))),
        "mit": np.empty((T, 16, 6)),
        "active": np.empty((T, 16, 6)),
        "sat": np.empty((T, 16), dtype=np.int32),
        "clocks": np.empty((T, 6)),
        "obs": np.zeros((T, 271), dtype=np.float32),
    }
    active = []
    costs = []
    y = []
    accepted = []
    slow = []
    prev = design.ZERO
    old = np.zeros(16)
    reset_cost = 0.0
    tail_saturations = 0
    mat = np.empty(9)
    first = last = None
    angle0 = None
    for t in range(T):
        warm = t < 65
        cmd = design.ZERO if warm else (0.0, 0.0, seq[t - 65])
        visible = t >= start and design.falling(prev, cmd)
        if not warm:
            trace["obs"][t] = features(hist, world, cmd)
        if visible:
            active.append(t)
            if probe:
                ctrl.request(np.zeros(16))
        if t >= off:
            y.append(design.yaw(world.data))
            if t == off:
                angle0 = y[0]
        before = world.saturation.sum()
        action = world.step(cmd, "stand" if warm else "walk")
        count = world.saturation.sum() - before
        delta = ctrl.delta if probe else np.zeros(16)
        if not visible:
            tl.need(not delta.any(), "residual outside deceleration")
        if visible:
            mj.mju_quat2Mat(mat, world.data.qpos[3:7])
            local = mat.reshape(3, 3).T @ world.data.qvel[:3]
            vel = np.r_[local[:2], world.data.qvel[5]]
            scaled = (vel - ctrl.velocity) / [0.4, 0.16, 0.36]
            costs.append(
                [*(scaled**2), 0.1 * np.mean(((delta - old) / LIMIT) ** 2), count / 40]
            )
            accepted.append(ctrl.velocity[2])
            slow.append(ctrl.slow_mix)
            if ctrl.slow_mix and first is None:
                first = t - off
            if ctrl.slow_mix:
                last = t - off
        if t >= off + 18:
            if t == off + 18:
                reset_cost = 0.1 * np.mean((old / LIMIT) ** 2)
            tail_saturations += count
        trace["qpos"][t] = world.data.qpos
        trace["qvel"][t] = world.data.qvel
        trace["mit"][t] = action
        trace["sat"][t] = world.saturation
        trace["active"][t] = world.active
        trace["clocks"][t] = (
            ctrl.angle,
            ctrl.offset,
            ctrl.slow_angle,
            ctrl.slow_mix,
            ctrl.anchor,
            ctrl.scale,
        )
        prev = cmd
        old = delta.copy()
    tl.need(active == list(range(off, off + 18)) and len(y) == 93, "phase contract")
    dy = np.unwrap(y) - angle0
    goal = 0.02 * np.sum(accepted)
    tl.need(
        abs(abs(goal) - REFERENCE) < 1e-13 and not any(ctrl.velocity),
        "wrong accepted area",
    )
    tail = dy[18:]
    track, final = angle_cost(tail, goal)
    speed, rate = [np.linalg.norm(q) for q in np.split(world.data.qvel[:6], 2)]
    stop = speed / 0.03 + rate / 0.06 + tail_saturations / 40
    series = np.array(costs).sum(axis=1)
    baseline = series.sum() + stop
    series[-1] += reset_cost + stop + track + final
    tl.need(
        np.isfinite(series).all() and all(np.isfinite(v).all() for v in trace.values()),
        "nonfinite",
    )
    summary = dict(
        steps=T,
        active=len(active),
        width=trace["obs"].shape[1],
        phase_start=first,
        phase_end=last,
        slow_ticks=np.count_nonzero(slow),
        slow_max=max(slow),
        stop_ok=int(speed < 0.03 and rate < 0.06),
        clips=world.saturation.sum(),
        limits=(abs(trace["mit"][:, 12:, 1]) >= 15.0).sum(),
        area_deg=np.degrees(goal),
        final_deg=np.degrees(np.median(tail[-25:])),
        error_deg=np.degrees(np.median(tail[-25:]) - goal),
        stop_cost=stop,
        g04_form=baseline,
        reset=reset_cost,
        trajectory=track,
        terminal=final,
        total=series.sum(),
        discounted_return=-(series @ np.power(0.99, np.arange(18))),
    )
    return summary, trace


def pair(job):
    i, c, mu = job
    raw = source(c)
    v, e, _ = rep.plan(c)
    unique = shape(raw)
    np.testing.assert_array_equal(unique, v)
    for k in rep.MODES:
        np.testing.assert_array_equal(require(c, raw, rep.encode(v, k, e)), v)
    tl.need(len(np.unique(abs(v[e : e + 18]).astype("f"))) == 18, "time ambiguous")
    base, curves = run_ref(v, c, mu, False)
    zero, other = run_ref(unique, c, mu, True)
    tl.need(base == zero, "summary changed")
    h = sha256()
    for key, a in curves.items():
        np.testing.assert_array_equal(a, other[key], err_msg=key)
        h.update(a.tobytes())
    return dict(
        case=i,
        **c,
        mu=mu,
        **base,
        zero_exact=1,
        raw_sha=sha256(raw.tobytes()).hexdigest(),
        trace_sha=h.hexdigest(),
    ), curves


def check(job):
    return pair(job)[0]


def run(out, workers):
    jobs = [(j, c, mu) for j, c in enumerate(PLAN) for mu in design.SURFACES]
    with (out.parent / "plan/解析预检.csv").open(encoding="utf-8-sig") as f:
        original = list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(check, jobs))
    for z, r in zip(rows, original, strict=True):
        tl.need(
            z["clips"] == z["limits"] == 0
            and z["stop_ok"]
            and z["steps"] == int(r["total_ticks"]),
            "gates",
        )
        for field in ("area_deg", "final_deg", "error_deg"):
            tl.need(abs(z[field] - float(r[field])) < 1e-10, "replay changed " + field)
    summary = []
    for mu in design.SURFACES:
        pick = [r for r in rows if r["mu"] == mu]
        stats = {
            k: sum(d[k] for d in pick)
            for k in (
                "steps",
                "active",
                "stop_cost",
                "g04_form",
                "trajectory",
                "terminal",
                "total",
                "discounted_return",
            )
        }
        summary.append(
            dict(
                mu=mu,
                cases=len(pick),
                **stats,
                extra_fraction=(stats["trajectory"] + stats["terminal"])
                / stats["total"],
                slow_min=min(z["slow_ticks"] for z in pick),
                slow_max=max(z["slow_ticks"] for z in pick),
            )
        )
    tl.table(out / "零输出一致性.csv", rows)
    tl.table(out / "末拍计分.csv", summary)
    tl.dump(
        out / "contract.json",
        dict(
            raw_unique=len(set(r["raw_sha"] for r in rows)),
            analytic_pairs=len(rows),
            command_variants=len(rep.MODES),
            zero_matches=sum(z["zero_exact"] for z in rows),
            trainable=False,
            ppo_samples=0,
            updates=0,
            deployments=0,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
