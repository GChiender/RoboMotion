"""Cross-check the entry trajectory using an independent time integral and ramp solver."""

import numpy as np
from core_v03.controller import DT, LOW
from reverse import SLEW, DELAY
from angle_control import Approach
from guard_review import ident
from queue_totals import checks
from review import check, close


def recover(d, n):
    q = d["packet"][: 4 * n]
    check(q.shape == (n * 4, 6) and np.isfinite(q).all(), "packet length")
    buf = np.vstack((np.r_[d["gyro"][0], d["down"][0]], q))
    a, b = buf[:, 4:6].T
    check((b <= -0.65).all(), "gravity")
    w = -(a * buf[:, 1] + b * buf[:, 2]) / (a * a + b * b)
    integral = np.r_[0.0, np.cumsum((w[1:] + w[:-1]) * (DT / 8))]
    return (integral + DELAY * (w - w[0]))[::4], w[::4]


def residual(v):
    total = 0.0
    while v > SLEW * DT:
        v -= SLEW * DT
        total += v * DT
    return total


def slowest_ramp(left):
    lo, hi = 0.0, Approach.ceiling
    if hi * DT + residual(hi) <= left:
        return hi
    for _ in range(52):
        probe = (hi + lo) / 2
        if probe * DT + residual(probe) > left:
            hi = probe
        else:
            lo = probe
    return lo


def verify(d, r):
    _, (s, mu, z, n, g, m) = ident(r)
    start, first, last = (int(d[f]) for f in ("start", "waypoint", "off"))
    check(
        start - first == g
        and n <= first < 4 * n
        and start < last
        and len(d["request"]) == last + 500,
        "control boundaries",
    )
    x, w = recover(d, first)
    sign = np.sign(z)
    goal = n * DT * z
    remain = sign * (goal - x)
    check(np.all(remain[n:first] > 0) and remain[first] <= 0, "not first crossing")
    u = d["request"]
    ref = d["reference"]
    check(
        (u[:first] == z).all()
        and not u[first:start].any()
        and (u[start:last] * s * z > 0).all()
        and not u[last:].any()
        and not ref[first:start].any()
        and not ref[last:].any(),
        "request or zero reference",
    )
    previous = Approach.ceiling
    expected = []
    check(r["version"] in ("horizon", "ramp"), "method")
    for left, v in zip(remain[:-1], w[:-1]):
        bound = (
            (max(0.0, left) - residual(max(0.0, sign * v))) / Approach.horizon
            if r["version"] == "horizon"
            else slowest_ramp(max(0.0, left))
        )
        previous = max(LOW, min(abs(z), Approach.ceiling, bound, previous + SLEW * DT))
        expected.append(sign * previous)
    np.testing.assert_allclose(expected, ref[:first], atol=1e-9, rtol=0)
    initial = np.r_[0.0, d["accepted"][:-1]]
    expected = initial + np.clip(ref - initial, -SLEW * DT, SLEW * DT)
    np.testing.assert_allclose(d["accepted"], expected, atol=1e-12, rtol=0)
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    entry = y[first] - np.degrees(goal)
    gap = y[start] - y[first]
    changed = int(np.sum(np.abs(ref[:first]) < Approach.ceiling - 1e-9))
    check(changed == int(r["approach_steps"]), "incorrect slowdown counter")
    close(
        [entry, gap, sign * ref[first - 1], d["gyro"][first, 2], d["gyro"][start, 2]],
        [
            float(r[k])
            for k in (
                "first_error",
                "gap_turn",
                "last_reference",
                "entry_rate",
                "restart_rate",
            )
        ],
        "entry estimate",
    )
    return dict(
        entry=float(entry),
        gap=float(gap),
        entry_speed=float(w[-1]),
        slower_steps=changed,
        held_s=DT * np.count_nonzero(np.abs(ref[:first]) <= LOW + 1e-8),
    )


def trace_table(previous, current):
    check(previous and previous.keys() == current.keys(), "unmatched trajectories")
    result = []
    for k in sorted(previous):
        a, b = previous[k], current[k]
        check(
            k == ident(a) == ident(b)
            and all(a[x] == b[x] for x in ("target_deg", "first_goal", "last_goal")),
            "targets changed",
        )
        sa, sb = checks(a), checks(b)
        row = dict(
            version=b["version"],
            **{x: b[x] for x in "label sign mu r n g m".split()},
            fail=sb["fail"],
            pass1=sb["pass1"],
            old_pass1=sa["pass1"],
            before=sa["all_angles"],
            after=sb["all_angles"],
        )
        for v in (
            "first_error",
            "gap_turn",
            "short_error",
            "error",
            "late_error",
            "relative_error",
            "max_xy",
            "cycle_rl_20n",
            "first_s",
            "active_s",
        ):
            row["old_" + v] = float(a[v])
            row[v] = float(b[v])
        row["all_peak_old"] = sa["all_peak"]
        row["all_peak"] = sb["all_peak"]
        row["total_s"] = row["first_s"] + row["active_s"]
        row["delta_s"] = row["total_s"] - row["old_first_s"] - row["old_active_s"]
        result.append(row)
    return result
