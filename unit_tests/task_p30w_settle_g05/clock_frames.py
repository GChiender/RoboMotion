"""Compare nearest-frame associations with past-only board timestamp joins.
Indices refer to the unmodified local NPZ. No images or targets are training inputs.
"""

from itertools import product
import numpy as np
from time_weights import ca, real, integral, intervals
from review import BASE, check, close, rows
from measure import tl


def causal_index(t, stamp, budget):
    i = int(t.searchsorted(stamp, side="right")) - 1
    if i < 0 or int(stamp) - int(t[i]) > budget:
        return None, None
    return i, int(stamp) - int(t[i])


def observations():
    d = ca.raw()
    meta = ca.read(ca.METADATA)
    t = d["imu_board_ns"]
    out = []
    for s in (4, 5):
        name = f"D{s:02}"
        x, y = real.prior(t, np.array(meta[s - 1]["command_intervals"][0]["board_ns"]))
        section = slice(x, y + 1)
        b = intervals(t[section])
        h = intervals(d["imu_host_mono_ns"][section])
        a = d["imu"][section]
        native = real.attitude_check(a, t[section])
        v = a[:, 6:10]
        p, q, r, s = (v / np.linalg.norm(v, axis=1)[:, None]).T
        sy, sz = 2 * (q * r + s * p), 1 - 2 * (p * p + q * q)
        rate = (sy * a[:, 4] + sz * a[:, 5]) / (sy * sy + sz * sz)
        reference = integral(rate, b)
        diff = integral(rate, h) - reference
        elapsed = np.cumsum(b)
        lag = 1000 * np.cumsum(h - b)
        nominal = integral(rate, np.full_like(h, 0.005)) - reference
        check(len(diff) == y - x, "frames")
        origin = real.yaw(v)
        close(
            reference[-1] - np.degrees(origin[-1] - origin[0]),
            native["final_delta_deg"],
            "turn",
        )
        out.extend(
            dict(
                source=name,
                frame=j,
                board_s=z,
                span_change_ms=l,
                host_error_deg=e,
                nominal_error_deg=g,
            )
            for j, (z, l, e, g) in enumerate(
                [(0.0, 0.0, 0.0, 0.0), *zip(elapsed, lag, diff, nominal, strict=True)]
            )
        )
    return out


def alignment(d, meta):
    channels = ("imu", "state", "target", "cmd")
    for s in channels:
        intervals(d[s + "_board_ns"])
    spans = [
        (i + 1, *a["command_intervals"][0]["board_ns"])
        for i, a in enumerate(meta)
        if a.get("command_intervals")
    ]
    out = []
    overview = []
    for z in (0, 2):
        k = f"video{z}_"
        v, near, seq = (d[k + tag] for tag in ("board_ns", "imu_index", "sequence"))
        t = d["imu_board_ns"]
        intervals(v)
        check(
            np.all(np.diff(seq) == 1) and len(v) == len(seq) == len(near),
            "video timeline",
        )
        a = []
        for ts, i, frame in zip(v, near, seq, strict=True):
            active = [n for n, x, y in spans if x <= ts < y]
            check(len(active) <= 1, "overlapping commands")
            n = active[0] if active else None
            r = dict(
                camera=z,
                sequence=int(frame),
                video_board_ns=int(ts),
                block=f"D{n:02}" if n else "",
                status=meta[n - 1]["strict_export"] if n else "outside",
                imu_nearest=int(i),
                imu_nearest_age_ns=int(ts) - int(t[i]),
                imu_nearest_future=int(ts < t[i]),
            )
            for s in channels:
                idx, age = causal_index(
                    d[s + "_board_ns"], ts, real.MAX_MS[s] * 1_000_000
                )
                r[s + "_index"] = "" if idx is None else idx
                r[s + "_prior_ns"] = "" if age is None else age
            j = r["imu_index"]
            check(
                j != "" and 0 <= j < len(t) - 1 and t[j] <= ts < t[j + 1],
                "IMU brackets",
            )
            check(
                i in (j, j + 1)
                and abs(int(t[i]) - int(ts)) == min(ts - t[j], t[j + 1] - ts),
                "wrong reference",
            )
            a.append(r)
        overview.append(
            dict(
                camera=z,
                count=len(a),
                rotations=sum(r["block"] in ("D04", "D05", "D06", "D07") for r in a),
                future=sum(r["imu_nearest_future"] for r in a),
                prior_max_ms=max(r["imu_prior_ns"] for r in a) / 1e6,
                near_advance_ms=-min(r["imu_nearest_age_ns"] for r in a) / 1e6,
                **{
                    s + "_unavailable": sum(r[s + "_index"] == "" for r in a)
                    for s in channels
                },
            )
        )
        out.extend(a)
    return out, overview


def records():
    a, b = alignment(ca.raw(), ca.read(ca.METADATA))
    return {"camera_prior": a, "camera_summary": b, "clock_series": observations()}


if __name__ == "__main__":
    results = records()
    for name, a in results.items():
        tl.table(BASE / "sample_clocks" / (name + ".csv"), a)
    print(results["camera_summary"])
