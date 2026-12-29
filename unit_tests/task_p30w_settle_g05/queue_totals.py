"""Recalculate three-window acceptance from physical measures and the unmodified motion key."""

import math
import numpy as np
from review import BASE, check, rows, fingerprint
from guard_review import ident
from stand_guard import problems
from queue_plan import inspect
from queue_suite import FILES as QUANTUM_FILES
from core_v03.controller import DT
from angle_control import Approach


def quantized(stage):
    if stage not in ("focus", "short", "mirror"):
        raise ValueError(stage)
    return inspect(BASE / ("quantum_" + stage), stage, "quantum", QUANTUM_FILES)


def classify(r):
    angle = lambda f: abs(float(r[f]))
    worst = max(angle(f) for f in ("short_error", "error", "late_error"))
    peak = max(angle(f) for f in ("cycle_wz", "late_wz"))
    heading = max(angle(f) for f in ("cycle_psi_dot", "late_heading"))
    transient = max(peak, heading)
    wheel = max(angle(f) for f in ("pre_peak", "final_peak", "late_peak", "late_pre"))
    still = all(int(r[f]) == 1 for f in ("short_quiet", "quiet500", "late_still"))
    clipped = any(int(r[f]) != 0 for f in ("clips", "pre", "wheel", "late_clips"))
    first = angle("first_error")
    invalid = (
        transient > 1.3
        or wheel >= 15
        or not still
        or clipped
        or r["status"] != "released"
        or int(r["zero_ticks"]) != 200
        or first > 2
    )
    tolerance = max(first, worst)
    return dict(
        fail=int(invalid or worst > 2),
        pass1=int(not invalid and tolerance <= 1),
        pass05=int(not invalid and tolerance <= 0.5),
        worst=worst,
        all_angles=tolerance,
        peak=peak,
        heading=heading,
        yaw_peak=transient,
        wheel_max=wheel,
        blocked=int(clipped),
        unsettled=int(not still),
        over=int(transient > 1.3),
        angle_fail=int(tolerance > 2),
        rl_peak=max(angle("cycle_rl_n"), angle("late_peak_rl")),
        all_peak=max(angle("cycle_all_n"), angle("late_load")),
    )


def checks(r):
    label, (s, mu, w, n, g, m) = ident(r)
    for key in (
        "prior_sha",
        "mit_hash",
        "request_sha",
        "packet_hash",
        "initial_mit",
        "final_mit",
    ):
        fingerprint(r[key])
    first, last = map(math.degrees, (w * n * DT, w * m * s * DT))
    t = round(float(r["first_s"]) / DT)
    v = round(float(r["active_s"]) / DT)
    check(
        t >= n and v > 0 and int(r["frames"]) == 4 * (t + g + v),
        "control and gyro count",
    )
    for f, a in [
        ("first_s", t * DT),
        ("active_s", v * DT),
        ("first_goal", first),
        ("last_goal", last),
        ("target_deg", first + last),
        ("error", float(r["final_deg"]) - first - last),
        ("short_error", float(r["error"]) - float(r["drift_after_1500_deg"])),
        ("late_error", float(r["error"]) + float(r["late_drift"])),
        ("relative_error", float(r["final_deg"]) - float(r["restart_yaw"]) - last),
    ]:
        check(
            math.isclose(a, float(r[f]), abs_tol=2e-9, rel_tol=0), ("inconsistent", f)
        )
    check(float(r["accepted_peak"]) <= Approach.ceiling + 1e-12, "accepted rate")
    for bound, f in [(1500, "short_quiet"), (4000, "quiet500"), (10000, "late_still")]:
        a = float(r["late_last_ms"])
        if bound - 500 < a <= bound:
            check(int(r[f]) == 0, "speed breach in a quiet window")
        if a <= bound - 500:
            check(int(r[f]) == 1, "invalid quiet flag")
    c = classify(r)
    check(
        c["fail"] == int(r["extended_failed"]) == int(bool(problems(r))),
        "disagrees with recomputed measurements",
    )
    return c


def summarize(tag, a, verify=False):
    check(len(a) > 0, "empty partition")
    meta = [(checks if verify else classify)(r) for r in a]
    signal = lambda f: np.array([v[f] for v in meta])
    field = lambda f: np.array([float(v[f]) for v in a])
    num = len(a)
    out = dict(
        group=tag,
        count=num,
        motions=len({ident(v)[1] for v in a}),
        fails=int(signal("fail").sum()),
        pass2=num - int(signal("fail").sum()),
        pass1=int(signal("pass1").sum()),
        pass05=int(signal("pass05").sum()),
    )
    for f in ("blocked", "over", "unsettled", "angle_fail"):
        out[f] = int(signal(f).sum())
    for f in ("proposed_tick", "held_tick", "interior_steps"):
        out[f] = sum(int(v[f]) > 0 for v in a) if f in a[0] else ""
    for f in (
        "first_error",
        "short_error",
        "error",
        "late_error",
        "relative_error",
        "late_drift",
    ):
        v = abs(field(f))
        out.update(
            {
                f + "_" + n: x
                for n, x in dict(
                    max=v.max(),
                    mae=v.mean(),
                    p95=np.quantile(v, 0.95),
                    outside1=int(sum(v > 1)),
                    outside2=int(sum(v > 2)),
                ).items()
            }
        )
    for f in ("peak", "heading", "wheel_max", "rl_peak", "all_peak"):
        out[f] = signal(f).max()
    for f in ("max_xy", "tail_xy_max", "cycle_rl_20n", "late_last_ms", "tail_travel"):
        out[f] = field(f).max()
    out.update(
        frames=int(field("frames").sum()),
        physical_steps=int(sum((int(r["frames"]) // 4 + 500) * 40 for r in a)),
    )
    return out
