"""Existing P30W development recording only. No calibration or training input."""

from hashlib import sha256
import sys
import numpy as np
from measure import tl
from review import BASE, ROOT, check, close, rows
from core_v01 import real
import clock_audit as ca


def subsets(t):
    v = np.arange(len(t))
    out = {"native": v}
    for offset in range(4):
        out["phase_" + str(offset)] = np.unique(np.r_[0, v[offset::4], v[-1]])
    q = np.arange(t[0], t[-1], 20_000_000, dtype=np.int64)
    out["last_seen"] = np.unique(np.r_[real.prior(t, q), len(t) - 1])
    return out


def compare(a, t):
    real.check_clock(t, "imu")
    real.check_values(a, "imu")
    check(a.shape == (len(t), 10) and len(t) >= 5, "incomplete IMU data")
    v = a[:, 6:10]
    angle = real.yaw(v)
    x, y, z, w = (v / np.linalg.norm(v, axis=1)[:, None]).T
    sy = 2 * (y * z + w * x)
    sz = 1 - 2 * (x * x + y * y)
    check(sz.min() > 0.65, "invalid orientation")
    rate = (sy * a[:, 4] + sz * a[:, 5]) / (sy**2 + sz**2)
    out = []
    for name, q in subsets(t).items():
        s = np.diff(t[q]) * 1.0e-9
        delta = np.degrees(np.cumsum(0.5 * (rate[q[1:]] + rate[q[:-1]]) * s))
        observed = np.degrees(angle[q[1:]] - angle[q[0]])
        e = delta - observed
        if name == "native":
            total = delta[-1]
            ref = real.attitude_check(a, t)
            close(e[-1], ref["final_delta_deg"], "native reference")
            close(max(abs(e)), ref["peak_delta_deg"], "native peak")
        out.append(
            dict(
                strategy=name,
                samples=len(q),
                hz=(len(q) - 1) / s.sum(),
                min_gap_ms=s.min() * 1.0e3,
                max_gap_ms=s.max() * 1.0e3,
                angle_deg=observed[-1],
                gyro_deg=delta[-1],
                final_delta_deg=e[-1],
                peak_delta_deg=max(abs(e)),
                vs_native=delta[-1] - total,
            )
        )
    return out


def build():
    source = ca.raw()
    meta = ca.read(ca.METADATA)
    t = source["imu_board_ns"]
    host = source["imu_host_mono_ns"]
    check(np.all(np.diff(t) > 0), "repeated board time")
    table = []
    summary = []
    for i in (2, 4, 5, 6, 7):
        a = meta[i - 1]
        name = f"D{i:02d}"
        lo, hi = a["command_intervals"][0]["board_ns"]
        check(
            a["strict_export"] == ("exported" if i < 6 else "incomplete"),
            "version mismatch",
        )
        if i >= 4:
            np.testing.assert_array_equal(
                source["turn_command_board_ns"][i - 4], [lo, hi]
            )
        for extra in (0, 600):
            stop = hi + extra * 1_000_000
            x, y = real.prior(t, np.array([lo, stop]))
            check(
                y < len(t) - 1 and t[x] <= lo < t[x + 1] and t[y] <= stop < t[y + 1],
                "missing endpoint",
            )
            dt = np.diff(host[x : y + 1]) * 1.0e-6
            span = t[x : y + 1]
            values = source["imu"][x : y + 1]
            data = compare(values, span)
            head = dict(
                name=name,
                source_status=a["strict_export"],
                source_issues=a["issues"].get("telemetry_interval", 0),
                tail_ms=extra,
                start_lag_ms=(lo - t[x]) * 1.0e-6,
                end_lag_ms=(stop - t[y]) * 1.0e-6,
                seconds=(t[y] - t[x]) * 1.0e-9,
            )
            table.extend(dict(**head, **r) for r in data)
            summary.append(
                dict(
                    **head,
                    **data[0],
                    host_p99_ms=np.percentile(dt, 99),
                    host_max_ms=dt.max(),
                    host_gt20=int(sum(dt > 20)),
                    phase_lo_deg=min(r["vs_native"] for r in data[1:5]),
                    phase_hi_deg=max(r["vs_native"] for r in data[1:5]),
                    phase_peak=max(abs(r["vs_native"]) for r in data[1:5]),
                    last_seen_deg=data[-1]["vs_native"],
                    interval_sha=sha256(span.tobytes() + values.tobytes()).hexdigest(),
                )
            )
    return table, summary


def audit(folder=BASE / "archived_imu"):
    table, summary = build()
    for part, expected in [("sources", summary), ("intervals", table)]:
        found = rows(folder / (part + ".csv"))
        check(
            found == [{k: str(v) for k, v in r.items()} for r in expected],
            "different recording " + part,
        )
    return dict(
        source=real.SHA,
        session=real.SESSION,
        complete=["D02", "D04", "D05"],
        partial=["D06", "D07"],
        groups=len(summary),
        intervals=len(table),
    )


if __name__ == "__main__":
    folder = ROOT / sys.argv[1]
    folder.mkdir(exist_ok=False, parents=True)
    a, b = build()
    tl.table(folder / "intervals.csv", a)
    tl.table(folder / "sources.csv", b)
    print(audit(folder))
    for r in b:
        print(
            r["name"],
            r["tail_ms"],
            *[
                round(float(r[x]), 5)
                for x in (
                    "hz",
                    "angle_deg",
                    "final_delta_deg",
                    "phase_lo_deg",
                    "phase_hi_deg",
                    "last_seen_deg",
                    "host_gt20",
                )
            ],
        )
