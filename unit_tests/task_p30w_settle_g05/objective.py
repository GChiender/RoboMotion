"""Replay the frozen, deterministic 1-sigma probes and decompose the existing G05 score.
No actor, optimizer, stochastic samples, simulator truth in control, or held-out profile.
"""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from collections import defaultdict
from hashlib import sha256
import sys
import numpy as np
import mujoco as mj
from forward_only import PARAM
from preflight import frozen, contract, Overlay, World, LIMIT, SLEW, patterns
from review import BASE, ROOT, rows, check, close, finite, select, key
from measure import tl

DRIFT = 1.0e-10
PAIR = "mode window sign"
KINDS = tuple(patterns.actions())
WINDOWS = ("first", "last", "all")
MOTION = tuple(product(KINDS, WINDOWS, (-1, 1)))
PARTS = "longitudinal lateral yaw variation trajectory terminal stop_cost reset".split()


def cost(velocity_errors, deltas, coast_error, final_v):
    for data, shape in [
        (velocity_errors, (18, 3)),
        (deltas, (18, 16)),
        (coast_error, (75,)),
        (final_v, (6,)),
    ]:
        check(data.shape == shape and np.isfinite(data).all(), "incomplete motion")
    changes = np.diff(deltas, axis=0, prepend=np.zeros((1, 16)))
    check(
        np.all(abs(deltas) <= LIMIT + 1e-12) and np.all(abs(changes) <= SLEW + 1e-12),
        "projection",
    )
    reset = 0.1 * np.mean((deltas[-1] / LIMIT) ** 2)
    speed = np.linalg.norm(final_v[:3]) / 0.03 + np.linalg.norm(final_v[3:6]) / 0.06
    movement = (velocity_errors / [0.4, 0.16, 0.36]) ** 2
    variation = 0.1 * np.mean((changes / LIMIT) ** 2, axis=1)
    yaw = coast_error / PARAM["yaw_normalizer_rad"]
    arc = np.mean(yaw**2)
    terminal = np.median(yaw[-25:]) ** 2
    series = movement.sum(axis=1) + variation
    series[-1] += reset + arc + terminal + speed
    gamma = np.power(PARAM["gamma"], np.arange(18))
    out = dict(
        zip(
            PARTS,
            [*movement.sum(axis=0), variation.sum(), arc, terminal, speed, reset],
            strict=True,
        )
    )
    close(sum(out.values()), series.sum(), "decomposition")
    return dict(**out, total=series.sum(), discounted_return=-gamma @ series)


def run_motion(w0, v, plan):
    w = deepcopy(w0)
    origin = w.tick
    sensor = np.empty((93 * 40, 10))

    def receive(m, d):
        i = w.tick - origin - 1
        sensor[i, :6] = d.qvel[:6]
        sensor[i, 6:] = d.qpos[3:7]

    w.contact_callback = receive
    start = w.data.qpos[:2].copy()
    y = np.empty(93)
    a = np.empty((18, 16))
    dx = np.empty((18, 3))
    pos = np.empty((93, 2))
    mat = np.empty(9)
    tilt = -1.0
    pre = wheel = 0
    for i, z in enumerate(v):
        y[i] = contract.design.yaw(w.data)
        if i < 18:
            w.controller.request(plan[i])
        u = w.step((0.0, 0.0, z))
        pre += int(np.sum(abs(w.controller.pre) >= 15))
        wheel += int(np.sum(abs(u[12:, 1]) >= 15))
        check(abs(w.controller.velocity[2] - z) < 1e-12, "accepted speed")
        if i < 18:
            a[i] = w.controller.delta
            mj.mju_quat2Mat(mat, w.data.qpos[3:7])
            l = mat.reshape(3, 3).T @ w.data.qvel[:3]
            dx[i] = (l[0], l[1], w.data.qvel[5] - w.controller.velocity[2])
        else:
            check(not w.controller.delta.any() and z == 0, "tail action")
        pos[i] = w.data.qpos[:2] - start
        tilt = max(tilt, float(w.gravity()[2]))
    w.contact_callback = None
    check(w.tick - origin == len(sensor) and np.isfinite(sensor).all(), "physics")
    q, x, yq, z = sensor[:, 6:].T
    ny = 2 * (yq * z + q * x)
    nz = 1 - 2 * (x * x + yq * yq)
    heading = (ny * sensor[:, 4] + nz * sensor[:, 5]) / (ny**2 + nz**2)
    peak = max(abs(sensor[:, 5]).max(), abs(heading).max())
    quiet = int(
        np.linalg.norm(sensor[-1000:, :3], axis=1).max() < 0.03
        and np.linalg.norm(sensor[-1000:, 3:6], axis=1).max() < 0.06
    )
    clips = int(w.saturation.sum())
    issue = int(bool(clips or wheel or pre or peak > 1.3 or not quiet))
    tail = np.unwrap(y)[18:] - y[0]
    goal = 0.02 * sum(v[:18])
    err = tail - goal
    # No saturation charges on valid rows. Invalid rows retain diagnostic flags and
    # cannot be included in any comparison.
    result = cost(dx, a, err, w.data.qvel[:6])
    return dict(
        goal=np.degrees(goal),
        final=np.degrees(np.median(tail[-25:])),
        peak_error=np.degrees(abs(err).max()),
        peak_xy=np.linalg.norm(pos, axis=1).max(),
        tilt=np.degrees(np.arccos(np.clip(-tilt, -1.0, 1.0))),
        pre=pre,
        wheel=wheel,
        clips=clips,
        quiet=quiet,
        peak_rate=peak,
        issue=issue,
        **result,
    )


def jobs():
    table = rows(BASE / "preflight/mid.csv")
    plan = frozen()
    grouped = defaultdict(dict)
    for q in rows(BASE / "preflight/coupled.csv"):
        index = key(q, "case mu")
        pair = key(q, "mode window")
        check(pair not in grouped[index], "duplicate pair")
        grouped[index][pair] = q
    out = []
    for r, (i, c, mu) in zip(table, plan, strict=True):
        raw = contract.source(c)
        check(
            r["case"] == str(i)
            and r["mu"] == str(mu)
            and sha256(raw.tobytes()).hexdigest() == r["raw_sha"],
            "baseline",
        )
        tests = grouped[key(r, "case mu")]
        check(set(tests) == set(product(KINDS, WINDOWS)), "incomplete pairs")
        out.append((r, tests))
    check(len(out) == len(grouped) == 600, "extra physical records")
    return out


def run_one(job):
    r, tests = job
    i = int(r["case"])
    mu = float(r["mu"])
    c = contract.PLAN[i]
    seq = contract.shape(contract.source(c))
    w = contract.design.cd.physical(World(), mu)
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
    common = dict(case=i, mu=mu, history=c["history"], rate=c["rate"], gap=c["gap"])

    def evaluate(mode, window, sign, plan):
        return dict(
            **common,
            mode=mode,
            window=window,
            sign=sign,
            **run_motion(w, seq[-93:], plan),
        )

    zero = evaluate("none", "none", 0, np.zeros((18, 16)))
    for k in (
        "total",
        "trajectory",
        "terminal",
        "reset",
        "stop_cost",
        "discounted_return",
    ):
        close(zero[k], float(r[k]), k)
    close(zero["final"], float(r["final_deg"]), "zero angle")
    out = [zero]
    values = patterns.schedules(np.sign(c["rate"]))
    for m, b, s in MOTION:
        d = evaluate(m, b, s, values[m, b, s])
        src = tests[m, b]
        field = "plus_" if s > 0 else "minus_"
        for k, x in [("final", "final"), ("peak_xy", "xy"), ("tilt", "tilt_deg")]:
            close(d[k], float(src[field + x]), "unmatched " + k)
        out.append(d)
    return out


def compare_directions(data, partial=False):
    targets = (
        sorted(set(tuple(map(str, key(r, "case mu"))) for r in data))
        if partial
        else [(str(i), str(mu)) for i, c, mu in frozen()]
    )
    groups = select(
        [{k: str(v) for k, v in r.items()} for r in data],
        "case mu " + PAIR,
        [(*k, *y) for k in targets for y in (("none", "none", 0), *MOTION)],
    )
    out = []
    for i, mu in targets:
        base = groups[i, mu, "none", "none", "0"]
        check(int(base["issue"]) == 0, "reference anomaly")
        for name, window, sign in MOTION:
            r = groups[i, mu, name, window, str(sign)]
            for x in (r, base):
                check(
                    int(x["issue"]) == 0
                    and x["quiet"] == "1"
                    and not any(finite(x, "pre wheel clips"))
                    and 0 <= float(x["peak_rate"]) <= 1.3,
                    "motion flags",
                )
                vals = finite(x, " ".join(PARTS))
                check(min(vals) >= 0, "invalid terms")
                close(sum(vals), float(x["total"]), "cost breakdown")
                final, goal, terminal, ret = finite(
                    x, "final goal terminal discounted_return"
                )
                close(
                    terminal,
                    (np.radians(final - goal) / PARAM["yaw_normalizer_rad"]) ** 2,
                    "terminal error",
                )
                check(ret <= 0 and abs(ret) <= float(x["total"]) + 1e-9, "discount")
            check(
                key(r, "goal history rate gap") == key(base, "goal history rate gap"),
                "changed command",
            )

            def gain(a):
                return float(base[a]) - float(r[a])

            def err(a):
                return abs(float(a["final"]) - float(a["goal"]))

            dg = err(base) - err(r)
            dr = -gain("discounted_return")
            aa = dg > DRIFT
            rr = dr > DRIFT
            strict = (
                aa
                and rr
                and all(gain(k) >= -DRIFT for k in ("peak_error", "peak_xy", "tilt"))
            )
            out.append(
                dict(
                    case=i,
                    mu=mu,
                    mode=name,
                    window=window,
                    sign=sign,
                    angle_gain=dg,
                    return_gain=dr,
                    cost_gain=gain("total"),
                    peak_gain=gain("peak_error"),
                    xy_gain=gain("peak_xy"),
                    tilt_gain=gain("tilt"),
                    angle=int(aa),
                    better_return=int(rr),
                    joint=int(aa and rr),
                    strict=int(strict),
                    **{k + "_gain": gain(k) for k in PARTS},
                )
            )
    return out


def run(path, count):
    plan = jobs()
    path.mkdir(parents=True, exist_ok=False)
    data = []
    with ProcessPoolExecutor(count) as pool:
        for j, v in enumerate(pool.map(run_one, plan), 1):
            data.extend(v)
            if not j % 50:
                print(j, len(data), flush=True)
    tl.table(path / "runs.csv", data)
    changes = compare_directions(data)
    tl.table(path / "changes.csv", changes)
    print("completed", len(changes), "changes", flush=True)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
