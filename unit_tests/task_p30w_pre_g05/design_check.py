"""Read-only diagnostic design. No network, RNG, training, or weight I/O."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from core_v01 import real
from core_v01.world import World
from core_v02.residual import History
from core_v03.controller import TURNS
from core_v03.idle import Controller
import contact_diag as cd
import timeline as tl
from restart_map import ZERO, yaw
from affordance import falling

HIST = (("none", 0), ("same", 74), ("same", 75), ("opposite", 74), ("opposite", 75))
RATES = (-0.36, 0.36)
SURFACES = (0.7, 0.5, 0.9)


def plan(rate, history, gap, n):
    tl.need(rate in RATES and (history, gap) in HIST and n >= 150, "unknown case")
    level = 1 if history == "same" else -1
    prefix = (
        np.r_[np.full(250, level), np.zeros(18 + gap)]
        if history != "none"
        else np.empty(0)
    )
    start = len(prefix)
    end = start + n
    v = real.drive_filter(np.r_[prefix, np.ones(n), np.zeros(93)], rate, 0.2)
    idx = np.array(
        [
            i
            for i in range(start, len(v))
            if falling([0, 0, v[i - 1] if i else 0], [0, 0, v[i]])
        ]
    )
    return v, end, idx


def design():
    for block, rate, k, (history, gap) in product(range(4), RATES, range(5), HIST):
        f = TURNS[int(np.sign(rate))][0]
        n = 150 + round((4 * k + block) * 50 / (20 * f))
        yield dict(
            block=block + 1,
            rate=rate,
            phase_index=4 * k + block,
            n=n,
            history=history,
            gap=gap,
        )


def episode(job):
    c, mu = job
    rate, kind, gap, n = [c[k] for k in ("rate", "history", "gap", "n")]
    v, end, idx = plan(rate, kind, gap, n)
    start = end - n
    np.testing.assert_array_equal(idx, np.arange(end, end + 18))
    tl.need(not v[end + 18 :].any() and len(v) == end + 18 + 75, "tail")
    w = cd.physical(World(controller=Controller()), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    ctrl = w.controller
    history = History()
    nlimit = 0
    inputs = []
    records = []
    first_touch = None
    previous = ZERO
    outcome = "complete"
    for i, value in enumerate(v):
        cmd = (0.0, 0.0, value)
        obs = history.observe(w, cmd)
        if i == start:
            tl.need(not any(ctrl.velocity), "incomplete stop")
            if kind != "none":
                tl.need((ctrl.expiries == 1) == (gap == 75), "missing expiry")
                tl.need(not v[i - gap : i].any() and v[i - gap - 1] != 0, "gap length")
        if i >= start and falling(previous, cmd):
            angles = np.array([ctrl.angle, ctrl.offset]) * 2 * np.pi
            inputs.append(np.r_[obs, np.sin(angles), np.cos(angles)])
        pos = w.data.qpos[:2].copy()
        cur = yaw(w.data)
        tilt = np.degrees(np.arccos(np.clip(-w.down[2], -1.0, 1.0)))
        prev = w.saturation.sum()
        try:
            mit = w.step(cmd)
        except ValueError as exc:
            if str(exc) != "invalid mode or request" or w.down[2] <= -0.65:
                raise
            outcome = "attitude_reject"
            break
        limits = int((abs(mit[12:, 1]) >= 15).sum())
        nlimit += limits
        if (prev < w.saturation.sum() or limits) and first_touch is None:
            first_touch = i - end
        records.append(
            (cur, ctrl.velocity[2], pos, tilt, w.saturation.sum() - prev, limits)
        )
        previous = cmd
    base = dict(
        **c,
        mu=mu,
        active=len(inputs),
        total_ticks=w.tick // 40,
        clips=w.saturation.sum(),
        wheel_limits=nlimit,
        first_touch_from_off=first_touch,
        outcome=outcome,
    )
    if outcome != "complete":
        return base
    tl.need(
        np.shape(inputs) == (18, 269) and np.isfinite(inputs).all(),
        "bad observation contract",
    )
    y, accepted, xy, tilt, clips, limits = (
        np.asarray(k) for k in zip(*records, strict=True)
    )
    y = np.degrees(np.unwrap(y))
    dy = y[end:] - y[end]
    sign = np.sign(rate)
    area = np.degrees(0.02 * accepted[end:].sum())
    tl.need(abs(area - np.degrees(0.18 * rate)) < 1e-10, "unexpected area")
    stop = np.median(dy[-25:])
    speed, norm = (np.linalg.norm(u) for u in np.split(w.data.qvel[:6], 2))
    peak_xy = np.linalg.norm(xy[end:] - xy[end], axis=1).max()
    return dict(
        **base,
        area_deg=area,
        final_deg=stop,
        error_deg=stop - area,
        post_deg=stop - dy[18],
        peak_return_deg=(sign * dy).max() - sign * stop,
        active_clips=clips[idx].sum(),
        tail_clips=clips[end + 18 :].sum(),
        peak_tilt_deg=tilt.max(),
        peak_xy_m=peak_xy,
        first_phase_sin=inputs[0][-4],
        first_phase_cos=inputs[0][-2],
        remaining_speed=speed,
        remaining_rate=norm,
        stop_ok=int(speed < 0.03 and norm < 0.06),
    )


def report(rows):
    result = []
    for mu in SURFACES:
        for rate in (*RATES, 0):
            subset = [r for r in rows if r["mu"] == mu and rate in (0, r["rate"])]
            ok = [r for r in subset if r["outcome"] == "complete"]
            paired = {
                (r["n"], r["rate"], r["history"], r["gap"]): r["final_deg"] for r in ok
            }
            diffs = [
                abs(a - paired[k[:3] + (74,)])
                for k, a in paired.items()
                if k[-1] == 75 and k[:3] + (74,) in paired
            ]
            bad = [
                r
                for r in subset
                if r["outcome"] != "complete"
                or not r["stop_ok"]
                or r["clips"]
                or r["wheel_limits"]
            ]
            result.append(
                dict(
                    mu=mu,
                    rate=rate,
                    count=len(subset),
                    completed=len(ok),
                    unsafe=len(bad),
                    active_ticks=sum(r["active"] for r in subset),
                    total_ticks=sum(r["total_ticks"] for r in subset),
                    clips=sum(r["clips"] for r in subset),
                    limits=sum(r["wheel_limits"] for r in subset),
                    mae_deg=np.mean([abs(r["error_deg"]) for r in ok]) if ok else None,
                    worst_deg=max((abs(r["error_deg"]) for r in ok), default=None),
                    peak_return=max((r["peak_return_deg"] for r in ok), default=None),
                    pairs=len(diffs),
                    pair_max_deg=max(diffs, default=None),
                    paired_mean_deg=np.mean(diffs) if diffs else None,
                )
            )
    return result


def run(out, workers):
    plans = list(design())
    tl.need(
        len({(c["rate"], c["history"], c["gap"], c["n"]) for c in plans})
        == len(plans)
        == 200,
        "duplicate",
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(episode, product(plans, SURFACES)))
    tl.table(out / "拟议序列.csv", plans)
    tl.table(out / "解析预检.csv", rows)
    tl.table(out / "预检分组.csv", report(rows))
    tl.dump(
        out / "accounting.json",
        dict(
            stage="research_only",
            trained=False,
            policy_samples=0,
            updates=0,
            robot_io=False,
            design_groups=4,
            nominal_unique=len(plans),
            analytic_runs=len(rows),
            actual_total_ticks=sum(r["total_ticks"] for r in rows),
            nominal_candidate_steps=sum(r["active"] for r in rows if r["mu"] == 0.7),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
