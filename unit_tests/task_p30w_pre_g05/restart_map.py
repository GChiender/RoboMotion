"""R1/R2 paired phase interventions in isolated MuJoCo worlds."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import timeline as tl
from core_v01 import real
from core_v01.world import World
from core_v02.residual import History
from core_v03 import idle, settling

OLD = tl.OLD / "development/fade01/phase_trials.csv"
HASH = "4a90d715580c344b10343cf5ab7ac325511cd0602e7797160804d94f4077ba04"
ZERO = (0.0, 0.0, 0.0)


def shaped(w, sign, n, m, gap):
    gap = gap + 2 * (round(0.2 / 0.02) - 1)
    j = n + gap
    k = j + m + 18
    cmd = np.r_[np.full(n, w), np.zeros(gap), np.full(m, sign * w), np.zeros(75 + 18)]
    return real.drive_filter(cmd, 1.0, 0.2), j, k


def warm(cls):
    world = World(controller=cls())
    for _ in range(65):
        world.step(ZERO, "stand")
    return world


def yaw(d):
    a, x, y, z = d.qpos[3:7]
    return np.arctan2(2 * (a * z + x * y), 1 - 2 * (y * y + z * z))


def fork(world, mode):
    w = deepcopy(world)
    if mode == "forget":
        w.controller._forget()
    elif mode != "keep":
        tl.need(isinstance(mode, float), "invalid freeze")
        w.controller.elapsed = mode
    return w


def finish(w, profile, coast, stand=False):
    ctl = w.controller
    before = ctl.calf_adjustments.sum()
    history = History()
    n = len(profile)
    target = np.zeros((n, 16, 6))
    y = np.zeros(n)
    obs = []
    start = w.data.qpos[:2].copy()
    distance = tilt = 0.0
    for i, value in enumerate(profile):
        y[i] = yaw(w.data)
        cmd = (0.0, 0.0, value)
        obs.append(history.observe(w, cmd))
        target[i] = w.step(cmd, "stand" if i >= coast and stand else "walk")
        if i == 0:
            offset = ctl.offset
        distance = max(distance, np.linalg.norm(w.data.qpos[:2] - start))
        tilt = max(tilt, np.arccos(np.clip(-w.down[2], -1.0, 1.0)))
    dy = np.degrees(np.unwrap(y) - y[0])
    end = np.median(dy[-25:])
    speed, rate = [np.linalg.norm(q) for q in np.split(w.data.qvel[:6], 2)]
    r = dict(
        offset_deg=offset * 360,
        first_cycle_deg=dy[24],
        at_release_deg=dy[coast],
        tail_deg=end - dy[coast],
        final_deg=end,
        clips=w.saturation.sum(),
        wheel_limit=(abs(target[:, 12:, 1]) >= 15).sum(),
        calf_adjustments=ctl.calf_adjustments.sum() - before,
        speed=speed,
        rate=rate,
        peak_tilt_deg=np.degrees(tilt),
        peak_xy_m=distance,
        stop_ok=int(speed < 0.03 and rate < 0.06),
    )
    return r, (dy, target, np.array(obs))


def phase_job(job):
    w, sign, n = job
    world = warm(settling.Controller)
    for v in [w] * n + [0.0] * 74:
        world.step((0.0, 0.0, v))
    elapsed = float(world.controller.elapsed)
    outcomes = {}
    trajectories = {}
    for gap in (74, 75):
        if gap == 75:
            world.step(ZERO)
        ctl = world.controller
        tl.need(
            ctl.quiet_frames >= 10
            and ctl.direction
            and not any(ctl.velocity)
            and not ctl.blend,
            "not a qualifying stop",
        )
        for mode in ["keep", "forget"] + (["freeze"] if gap == 75 else []):
            branch = fork(world, elapsed if mode == "freeze" else mode)
            for a, b in (
                (world.data.qpos, branch.data.qpos),
                (world.data.qvel, branch.data.qvel),
                (world.active, branch.active),
            ):
                np.testing.assert_array_equal(a, b)
            out, traj = finish(branch, [w * sign] * 150 + [0.0] * 75, 150, stand=True)
            key = mode + str(gap)
            outcomes[key] = dict(w=w, sign=sign, n=n, branch=key, **out)
            trajectories[key] = traj
    x = outcomes
    key = "keep74"
    before = x[key]
    after = x["forget75"]
    r = dict(w=w, sign=sign, n=n)
    for gp in ("74", "75"):
        left, right = [trajectories[a + gp] for a in ["keep", "forget"]]
        k = tl.first(np.any(left[1] != right[1], axis=(1, 2)))
        np.testing.assert_array_equal(left[2][: k + 1], right[2][: k + 1])
        np.testing.assert_array_equal(left[0][: k + 1], right[0][: k + 1])
        r["mit_first_change_ms_" + gp] = 20 * k
        r["first_leg_rad_" + gp] = abs(left[1][k, :12, 0] - right[1][k, :12, 0]).max()
        r["first_wheel_rad_s_" + gp] = abs(
            left[1][k, 12:, 1] - right[1][k, 12:, 1]
        ).max()
    for field in ["at_release_deg", "tail_deg", "final_deg"]:
        p = {k: row[field] for k, row in x.items()}
        r["observed_" + field] = p["forget75"] - p[key]
        r["wait_if_clear_" + field] = p["forget75"] - p["forget74"]
        r["clear_at_74_" + field] = p["forget74"] - p[key]
        r["wait_if_keep_" + field] = p["keep75"] - p[key]
        r["clear_at_75_" + field] = p["forget75"] - p["keep75"]
        r["fixed_clock_wait_" + field] = p["freeze75"] - p[key]
        r["advance_only_" + field] = p["keep75"] - p["freeze75"]
    r["initial_deg"] = before["final_deg"]
    r["later_deg"] = after["final_deg"]
    return r, list(outcomes.values()), np.stack([t[0] for t in trajectories.values()])


def filtered(job):
    w, sign, m, gap = job
    profile, j, off = shaped(w, sign, 250, m, gap)
    world = warm(idle.Controller)
    for v in profile[:j]:
        world.step((0.0, 0.0, v))
    ctl = world.controller
    tl.need(
        (profile[j - gap : j] == 0).all()
        and profile[j - gap - 1] != 0
        and profile[j] != 0,
        "wrong gap",
    )
    cleared = ctl.expiries
    quiet = ctl.quiet_frames
    summary, traces = finish(world, profile[j:], off - j)
    return dict(
        w=w,
        sign=sign,
        n=250,
        m=m,
        raw_gap=j - 250,
        zero_gap=gap,
        cleared=cleared,
        quiet=quiet,
        raw_release_deg=traces[0][m],
        **summary,
    )


def describe(v):
    b = abs(np.asarray(v, dtype=float))
    return dict(
        count=len(b),
        mean_abs=b.mean(),
        median_abs=np.median(b),
        p95_abs=np.percentile(b, 95),
        max_abs=b.max(),
    )


def run(folder, workers):
    tl.need(tl.digest(OLD) == HASH, "archive mismatch")
    with OLD.open(encoding="utf-8-sig") as f:
        legacy = {
            (
                float(x["w"]),
                int(x["sign"]),
                int(x["n"]),
                int(x["pause"]),
                x["variant"],
            ): float(x["second_deg"])
            for x in csv.DictReader(f)
            if x["variant"] in ("v035", "v037") and int(x["pause"]) <= 75
        }
    plans = list(product((-1.3, 1.3), (-1, 1), range(151, 174)))
    shaped_plans = list(
        product(
            (-0.18, 0.18, -0.36, 0.36, -1.3, 1.3), (-1, 1), (150, 250), range(73, 77)
        )
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(phase_job, plans))
        shaped_cases = list(ex.map(filtered, shaped_plans))
    pairs = [r for r, x, t in records]
    rows = [row for r, x, t in records for row in x]
    for row in rows:
        sk = (row["w"], row["sign"], row["n"])
        name = row["branch"]
        for p, v in [
            ("keep74", ("v035", "v037")),
            ("keep75", ("v035",)),
            ("forget75", ("v037",)),
        ]:
            if name == p:
                for ver in v:
                    prev = legacy.pop(sk + (int(name[-2:]), ver))
                    tl.need(abs(row["final_deg"] - prev) < 1e-10, "second yaw")
    tl.need(not legacy, "missing pairs")
    for r in pairs:
        for f in ("final_deg", "tail_deg", "at_release_deg"):
            t = r["observed_" + f]
            for code in [
                ("wait_if_clear", "clear_at_74"),
                ("fixed_clock_wait", "advance_only", "clear_at_75"),
            ]:
                tl.need(
                    abs(sum(r[k + "_" + f] for k in code) - t) < 1e-10, "decomposition"
                )
    adj = []
    for prev, r in zip(shaped_cases, shaped_cases[1:]):
        if r["zero_gap"] == 73:
            continue
        tl.need(
            all(prev[k] == r[k] for k in ["w", "sign", "m"])
            and prev["zero_gap"] + 1 == r["zero_gap"],
            "not paired",
        )
        adj.append(
            dict(
                w=prev["w"],
                sign=prev["sign"],
                m=prev["m"],
                pause=r["zero_gap"],
                cleared_change=r["cleared"] - prev["cleared"],
                raw_deg=r["raw_release_deg"] - prev["raw_release_deg"],
                shaped_deg=r["at_release_deg"] - prev["at_release_deg"],
                after_deg=r["tail_deg"] - prev["tail_deg"],
                final_deg=r["final_deg"] - prev["final_deg"],
            )
        )
    stats = {
        k: describe([p[k] for p in pairs])
        for k in pairs[0]
        if k.endswith("_deg") or "_ms_" in k
    }

    def counts(rr):
        return dict(
            n=len(rr),
            clips=sum(c["clips"] for c in rr),
            limit=sum(c["wheel_limit"] for c in rr),
            stop_failure=sum(1 - c["stop_ok"] for c in rr),
            calf_adjustments=sum(c["calf_adjustments"] for c in rr),
            peak_tilt_deg=max(c["peak_tilt_deg"] for c in rr),
        )

    summary = dict(
        direct=counts(rows),
        shaped=counts(shaped_cases),
        matches=368,
        paired=stats,
        tail_larger=sum(
            abs(r["observed_tail_deg"]) > abs(r["observed_at_release_deg"])
            for r in pairs
        ),
        access=max(pairs, key=lambda p: abs(p["observed_final_deg"])),
        shaped_worst=max(adj, key=lambda p: abs(p["final_deg"])),
        shaped_jump=[
            dict(
                end_gap=n,
                amp=w,
                **describe(
                    [
                        a["final_deg"]
                        for a in adj
                        if abs(a["w"]) == w and a["pause"] == n
                    ]
                ),
            )
            for w, n in product((0.18, 0.36, 1.3), (74, 75, 76))
        ],
    )
    tl.table(folder / "同状态重启.csv", rows)
    tl.table(folder / "重启差分.csv", pairs)
    tl.table(folder / "整形重启.csv", shaped_cases)
    tl.table(folder / "整形重启差分.csv", adj)
    tl.dump(folder / "restart.json", summary)
    with (folder / "restart.npz").open("xb") as f:
        np.savez_compressed(
            f,
            order=np.array([r["branch"] for r in rows[:5]]),
            trials=np.array(plans),
            deg=np.stack([t for _, _, t in records]),
        )
    print(counts(rows), counts(shaped_cases), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
