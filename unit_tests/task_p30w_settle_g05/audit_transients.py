"""Reconstruct development diagnostics for the early and late braking counterexamples."""

import numpy as np
from review import BASE, rows, key, check, close, load_trace
from delay_check import CONDITIONS
from driver_witness import rates, CRITICAL
from driver_balance import TOUCH
from brake_tail import LIMIT
from heading_drivers import named, reasons
from heading_repeat import verify_row
from guard_review import ident, summarize, detail, combine
from joint_guard import data
from rest_damping import RIGHT
from measure import tl


def score(d):
    t = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    p0 = int(d["off"])
    w = rates(d)
    v = abs(w).argmax()
    u = d["body"][:, 5]
    late = slice((p0 + 175) * 40, (p0 + 200) * 40)
    return dict(
        index=int(v),
        ms=(v + 1) * 0.5 - p0 * 20,
        peak_heading=max(abs(w)),
        peak_body=max(abs(u)),
        above_heading_ms=0.5 * sum(abs(w) > 1.3),
        above_body_ms=0.5 * sum(abs(u) > 1.3),
        motion_time=p0 * 0.02,
        final=np.median(t[p0 + 175 : p0 + 200]),
        last_w=max(abs(w[late])),
        travel_after=sum(abs(np.diff(t[p0 : p0 + 200]))),
        first_zero=t[p0],
        free_500=t[p0 + 25] - t[p0],
        late_drift=np.median(t[p0 + 175 : p0 + 200]) - np.median(t[p0 + 50 : p0 + 75]),
    )


def original():
    focus = rows(BASE / "fine_conditions/driver.csv")
    old = [
        r
        for f in sorted((BASE / "short_extension").glob("batch*.csv"))
        for r in rows(f)
    ]
    a = detail(old)
    c = data(BASE / "near_combination")
    ref = detail(c)
    check(set(ident(r) for r in focus) <= set(ref), "original examples lost")
    extra = rows(BASE / "results/heading_episodes.csv")
    for q in extra:
        if named(q) == CRITICAL:
            a[("nominal", CRITICAL)] = {**q, "label": "nominal"}
    for f in sorted((BASE / "heading_drivers").glob("focus_*.csv")):
        for r in rows(f):
            if named(r) == CRITICAL:
                a[ident(r)] = r
    return a


def read():
    a = original()
    out = []
    for k, name in [
        (CRITICAL, "critical_driver"),
        (RIGHT, "brake-tail-right"),
        (LIMIT, "brake-tail"),
    ]:
        for label in CONDITIONS:
            r = a[(label, k)]
            d = load_trace(BASE / name / (label + ".npz"))
            x = score(d)
            for f, s in (
                ("cycle_wz", "peak_body"),
                ("cycle_psi_dot", "peak_heading"),
                ("cycle_psi_ms", "above_heading_ms"),
                ("cycle_over_ms", "above_body_ms"),
                ("final_deg", "final"),
                ("release_deg", "first_zero"),
                ("drift_after_1500_deg", "late_drift"),
            ):
                close(float(r[f]), x[s], f)
            out.append(
                dict(
                    phase=name,
                    label=label,
                    **x,
                    error=r["error"],
                    short_error=r["short_error"],
                    failed=r["failed"],
                )
            )
    b = rows(BASE / "touch-diagnostic.csv")
    targets = [r for r in b if max(abs(float(r[f"final{j}"])) for j in range(4)) >= 15]
    check(len(targets) == 1 and targets[0]["t"] == "330", "balance onset")
    return out


if __name__ == "__main__":
    result = read()
    print(len(result), sum(int(x["failed"]) for x in result))
