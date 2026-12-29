"""Offline time-base check on the same IMU values. No resampling or controller tuning."""

from hashlib import sha256
from itertools import product
import numpy as np
from archived_imu import ca, real
from imu_quadrature import paired
from review import BASE, rows, check, close, load_trace
from guard_review import detail
from reverse import DELAY


def intervals(t):
    t = np.asarray(t)
    check(
        t.ndim == 1 and len(t) > 1 and t.dtype.kind == "i" and np.all(t[1:] > t[:-1]),
        "expected increasing signed board or host ns",
    )
    return np.diff(t) * 1e-9


def mids(rate):
    x = np.asarray(rate)
    check(x.ndim == 1 and len(x) > 1 and np.isfinite(x).all(), "nonfinite gyro")
    return 0.5 * (x[:-1] + x[1:])


def integral(rate, dt):
    v = mids(rate)
    check(
        v.shape == np.shape(dt) and np.all(dt > 0) and np.isfinite(dt).all(),
        "sample intervals",
    )
    return np.degrees(np.cumsum(v * dt))


def collect():
    d = ca.raw()
    meta = ca.read(ca.METADATA)
    t = d["imu_board_ns"]
    spans = {}
    out = []
    a = rows(BASE / "archived_imu" / "sources.csv")
    check(
        len(a) == 10
        and {(v["name"], int(v["tail_ms"])) for v in a}
        == set(product(("D02", "D04", "D05", "D06", "D07"), (0, 600))),
        "archive coverage",
    )
    for r in a:
        name = r["name"]
        lo, hi = meta[int(name[1:]) - 1]["command_intervals"][0]["board_ns"]
        start, end = real.prior(t, np.array([lo, hi + int(r["tail_ms"]) * 1_000_000]))
        window = slice(start, end + 1)
        v = d["imu"][window]
        check(
            sha256(t[window].tobytes() + v.tobytes()).hexdigest() == r["interval_sha"],
            "changed native interval",
        )
        b = intervals(t[window])
        h = intervals(d["imu_host_mono_ns"][window])
        q = v[:, 6:10]
        x, y, z, w = (q / np.linalg.norm(q, axis=1)[:, None]).T
        sy = 2 * (y * z + w * x)
        sz = 1 - 2 * (x * x + y * y)
        rate = (sy * v[:, 4] + sz * v[:, 5]) / (sy**2 + sz**2)
        ref = integral(rate, b)
        close(
            [ref[-1], h.max() * 1e3],
            [float(r["gyro_deg"]), float(r["host_max_ms"])],
            "archived native or host",
        )
        errors = {}
        for label, dt in (("nominal", np.full_like(b, 0.005)), ("host", h)):
            e = integral(rate, dt) - ref
            errors.update(
                {
                    label + "_" + k: x
                    for k, x in dict(
                        final_deg=e[-1],
                        peak_deg=np.max(abs(e)),
                        peak_frame=int(np.argmax(abs(e))) + 1,
                    ).items()
                }
            )
        out.append(
            dict(
                **{
                    k: r[k]
                    for k in "name source_status tail_ms samples gyro_deg min_gap_ms max_gap_ms host_max_ms host_gt20 interval_sha".split()
                },
                host_min_ms=1e3 * h.min(),
                host_sha=sha256(d["imu_host_mono_ns"][window].tobytes()).hexdigest(),
                **errors,
            )
        )
        if name in ("D04", "D05") and r["tail_ms"] == "0":
            check(
                r["source_status"] == "exported" and int(r["source_issues"]) == 0,
                "unusable source",
            )
            spans[name] = b, h
    return out, spans


def sensors(d):
    v = np.vstack([np.r_[d["gyro"][0], d["down"][0]], d["packet"]])
    w = -(v[:, 1] * v[:, 4] + v[:, 2] * v[:, 5]) / (v[:, 4] ** 2 + v[:, 5] ** 2)
    y = integral(w, np.full(len(w) - 1, 0.005))[3::4] + np.degrees(
        DELAY * (w[4::4] - w[0])
    )
    close(y[-1], paired(d, int(d["off"]))[1], "nominal stream")
    return w, y


def timing(rate, dt, ref):
    v = mids(rate)
    check(
        len(v) % 4 == 0
        and len(dt) >= len(v)
        and dt.shape == ref.shape
        and dt.ndim == 1
        and np.isfinite([dt, ref]).all()
        and np.min([dt, ref]) > 0,
        "clock span",
    )
    a = np.lib.stride_tricks.sliding_window_view(dt - ref, len(v))
    return np.degrees(np.cumsum(a * v, axis=1)[:, 3::4])


def slip(goal, n, k, y, delta):
    check(
        1 <= n <= k <= len(y)
        and goal != 0
        and delta.shape[1] == len(y)
        and np.isfinite(delta).all(),
        "index",
    )
    pre = np.sign(goal) * (y[n - 1 : k] + delta[:, n - 1 : k]) >= abs(goal)
    early = pre[:, :-1].any(axis=1)
    return dict(
        same=int(sum(~early & pre[:, -1])),
        early=int(sum(early)),
        not_yet=int(sum(~early & ~pre[:, -1])),
    )


def moments(v, key):
    a = np.abs(v)
    return {
        key + "_" + f: x
        for f, x in [
            ("median", np.median(a)),
            ("p95", np.percentile(a, 95)),
            ("max", a.max()),
            ("max_offset", int(np.argmax(a))),
        ]
    }


def replay(directory, examples, labels, spans):
    results = []
    refs = detail(rows(directory / "cases.csv"))
    check(set(refs) == set(product(labels, examples.values())), "trace inventory")
    for (tag, key), label in product(examples.items(), labels):
        d = load_trace(directory / (tag + "_" + label + ".npz"))
        r = refs[label, key]
        w, y = sensors(d)
        off, k, j = (int(d[x]) for x in ("off", "waypoint", "start"))
        goal = float(r["first_goal"])
        n = int(r["n"])
        check(
            sha256(d["packet"].tobytes()).hexdigest() == r["packet_hash"],
            "packet changed",
        )
        close(
            [y[-1], y[j - 1]],
            [float(r["imu_release"]), float(r["integrated_deg"])],
            "turn chronology",
        )
        check(slip(goal, n, k, y, np.zeros((1, off)))["same"] == 1, "nominal waypoint")
        for source, (b, h) in spans.items():
            be = timing(w, b, np.full_like(b, 0.005))
            he = timing(w, h, b)
            for name, drift in [("board_vs_5ms", be), ("host_vs_board", he)]:
                use = drift if name == "board_vs_5ms" else be + he
                count = slip(goal, n, k, y, use)
                check(sum(count.values()) == len(drift), "offsets")
                peak = np.max(np.abs(drift), axis=1)
                stats = {}
                for f, a in [
                    ("peak", peak),
                    ("waypoint", drift[:, k - 1]),
                    ("restart", drift[:, j - 1]),
                    ("zero", drift[:, -1]),
                ]:
                    stats.update(moments(a, f))
                m = int(np.argmax(peak))
                off_check = integral(
                    w, (h if name == "host_vs_board" else b)[m : m + len(w) - 1]
                )[3::4] + np.degrees(DELAY * (w[4::4] - w[0]))
                close(off_check, y + use[m], "largest shift recomputed")
                results.append(
                    dict(
                        source=source,
                        case=tag,
                        label=label,
                        contrast=name,
                        frames=len(w),
                        windows=len(drift),
                        waypoint_tick=k,
                        **count,
                        **stats,
                    )
                )
    return results


def summarize(a):
    cards = []
    for name in ("board_vs_5ms", "host_vs_board"):
        for src in ("D04", "D05", "combined"):
            d = [
                r
                for r in a
                if r["contrast"] == name and (src == "combined" or r["source"] == src)
            ]
            bad = max(d, key=lambda r: r["peak_max"])
            cards.append(
                dict(
                    source=src,
                    contrast=name,
                    records=len(d),
                    **{
                        f: sum(r[f] for r in d)
                        for f in ("windows", "same", "early", "not_yet")
                    },
                    **{
                        f: max(r[f] for r in d)
                        for f in ("peak_max", "waypoint_max", "restart_max", "zero_max")
                    },
                    worst_input=bad["case"],
                    worst_label=bad["label"],
                    worst_source=bad["source"],
                    worst_offset=bad["peak_max_offset"],
                )
            )
    return cards


if __name__ == "__main__":
    from queue_witness import CASES
    from delay_check import CONDITIONS

    a, dt = collect()
    for r in a:
        print(
            r["name"],
            r["tail_ms"],
            *(
                round(float(r[f]), 6)
                for f in ("nominal_final_deg", "host_final_deg", "host_peak_deg")
            ),
        )
    print(summarize(replay(BASE / "clock_traces", CASES, CONDITIONS, dt))[-1])
