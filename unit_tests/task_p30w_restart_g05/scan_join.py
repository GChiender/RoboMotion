"""Evaluate unmodified external commands with exact shared physics histories."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import numpy as np
from fixed_cases import rows, OLD, warm, schedule, tl, ZERO
from restart_map import yaw


def plan(mode):
    if mode == "smooth_short":
        return [("smooth", 0.9, -1.3, 250, g, 1, 250) for g in range(1, 17)]
    if mode == "short":
        return sorted(
            ("step", 0.9, r, 150, g, s, 150)
            for r, g, s in product((-1.3, 1.3), range(1, 31), (-1, 1))
        )
    if mode in ("edges", "boundary", "full", "neighbors", "high"):
        orig = rows(
            OLD
            / "carrier_scan"
            / (("edges" if mode in ("neighbors", "high") else mode) + ".csv")
        )
        keys = set()
        for s in orig:
            shape = s["shape"]
            mu, rate = map(float, (s["mu"], s["w"]))
            n, gap, sign, m = [int(s[k]) for k in ("n", "pause", "sign", "m")]
            if mode in ("neighbors", "high") and (mu != 0.9 or abs(rate) != 1.3):
                continue
            if mode == "neighbors" and sign != 1:
                continue
            if mode == "neighbors" and (
                rate != -1.3 or shape == "cosine" or (shape == "smooth" and m != 250)
            ):
                continue
            if mode == "neighbors":
                gaps = range(31, 46)
            elif mode == "high":
                gaps = range(max(0, gap - 2), gap + 3)
            else:
                gaps = (gap,)
            for p in gaps:
                keys.add((shape, mu, rate, n, p, sign, m))
        return sorted(keys)
    raise ValueError(mode)


def finish(w, seq, stand):
    y = []
    c = w.controller
    origin = w.data.qpos[:2].copy()
    z = w.down[2]
    prev = w.mit.copy()
    sat0 = int(w.saturation.sum())
    limit = pre = early = 0
    xy = jump = wheel = error = 0.0
    offset = None
    outcome = "complete"
    error_ref = 0.0
    for i, v in enumerate(seq):
        y.append(yaw(w.data))
        rate = w.gyro[2]
        try:
            u = w.step(
                (0.0, 0.0, v), "stand" if stand is not None and i >= stand else "walk"
            )
        except ValueError as exc:
            if str(exc) == "invalid mode or request" and w.down[2] > -0.65:
                outcome = "attitude_reject"
            elif str(exc) in (
                "calf projection infeasible",
                "no feasible hip position during settling",
            ):
                outcome = "projection_reject"
            else:
                raise
            break
        if i == 0:
            offset = c.offset * 360
        if i < 24:
            early = int(w.saturation.sum()) - sat0
            jump = max(jump, max(abs(prev[:12, 0] - u[:12, 0])))
            wheel = max(wheel, max(abs(prev[12:, 1] - u[12:, 1])))
        prev = u
        error += (rate - v) ** 2
        error_ref += abs(c.command_ref - v) * 0.02
        z = max(z, w.down[2])
        xy = max(xy, np.linalg.norm(w.data.qpos[:2] - origin))
        limit += int((abs(u[12:, 1]) >= 15).sum())
        pre += int((abs(c.pre) >= 15).sum())
    v, r = map(np.linalg.norm, np.split(w.data.qvel[:6], 2))
    ok = outcome == "complete"
    end = np.degrees(np.median(np.unwrap(y)[-25:]) - y[0]) if ok else None
    target = np.degrees(0.02 * seq.sum())
    return dict(
        outcome=outcome,
        refusal_ms=None if ok else (len(y) - 1) * 20,
        offset=offset,
        second_deg=end,
        requested_deg=target,
        error=end - target if ok else None,
        ref_change_deg=np.degrees(error_ref),
        rmse=(error / len(seq)) ** 0.5 if ok else None,
        prior_clips=sat0,
        clips=int(w.saturation.sum()),
        early=early,
        wheel_limit=limit,
        pre=pre,
        peak_xy_m=xy,
        tilt_deg=np.degrees(np.arccos(np.clip(-z, -1, 1))),
        jump_leg_rad=jump,
        jump_wheel=wheel,
        end_speed=v if ok else None,
        end_rate=r if ok else None,
        stopped=int(v < 0.03 and r < 0.06) if ok else None,
    )


def batch(job):
    (name, shape, mu, rate, n), cases = job
    start, _, _ = schedule(shape, rate, n, 0, 1, 150)
    w = warm(name, mu, start)
    now = 0
    data = []
    for gap, sign, m in sorted(cases):
        while now < gap:
            w.step(ZERO)
            now += 1
        before, after, stand = schedule(shape, rate, n, gap, sign, m)
        tl.need(
            len(before) == len(start) + gap
            and np.array_equal(before[: len(start)], start)
            and not any(before[len(start) :]),
            "prefix",
        )
        data.append(
            dict(
                branch=name,
                shape=shape,
                mu=mu,
                w=rate,
                n=n,
                pause=gap,
                sign=sign,
                m=m,
                **finish(deepcopy(w), after, stand),
            )
        )
    return data


def run(out, mode, names):
    groups = defaultdict(list)
    for name in names:
        for shape, mu, rate, n, gap, sign, m in plan(mode):
            groups[name, shape, mu, rate, n].append((gap, sign, m))
    jobs = sorted(groups.items(), key=lambda item: -len(item[1]))
    with ProcessPoolExecutor(max_workers=14) as ex:
        data = [r for group in ex.map(batch, jobs) for r in group]
    tl.table(out, data)
    for name in names:
        for mu in (0.7, 0.9):
            items = [r for r in data if r["branch"] == name and r["mu"] == mu]
            if not items:
                continue
            valid = [r for r in items if r["stopped"] == 1]
            print(
                name,
                mu,
                len(items),
                "unstopped",
                len(items) - len(valid),
                "clip",
                sum(r["clips"] > 0 for r in items),
                "touch",
                sum(r["wheel_limit"] > 0 for r in items),
                "max_angle_err",
                max((abs(r["error"]) for r in valid), default=None),
                flush=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
