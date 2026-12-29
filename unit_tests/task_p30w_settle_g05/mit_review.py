"""Check every original MIT selection and every measured-state comparison, without fitting."""

import sys
from collections import defaultdict
from hashlib import sha256
import numpy as np
import brake_native as b
from translational import estimate, mark
from review import BASE, rows, load_trace, check, close, select, key

MEASURES = {
    "yaw": "yaw_delta_deg",
    "leg": "leg_rmse",
    "wheel": "wheel_rmse",
    "gyro": "gyro_z",
}
GROUPS = ("exported", "incomplete")


def match(found, expected):
    check(
        found == {k: str(v) for k, v in expected.items()},
        "inconsistent numerical record",
    )


def delta(a, b):
    return abs(float(a)) - abs(float(b))


def compare(a, c):
    check(
        all(
            a[k] == c[k]
            for k in ("imu_n", "state_n", "actual_deg", "start_ms", "end_ms", "source")
        ),
        "different response windows",
    )
    v = {name + "_gain": delta(a[col], c[col]) for name, col in MEASURES.items()}
    return dict(
        **v,
        improved_all=int(min(v.values()) > 1.0e-10),
        crosses=int(float(a["yaw_delta_deg"]) * float(c["yaw_delta_deg"]) < 0),
    )


def inspect(raw, cases, folder, rolling):
    manifests = rows(folder / "manifest.csv")
    windows = rows(folder / "windows.csv")
    per = rows(folder / "axes.csv")
    check(
        (len(manifests), len(windows), len(per)) == (480, 2400, 38400),
        "incomplete manifest",
    )
    full = {}
    cross = 0
    summary = []
    for i, k in enumerate(b.jobs()):
        name, mu, queue, lag, origin = k
        c = cases[name]
        focus = c.t if origin == "grid" else c.edge
        begin = focus - lag * b.MS
        init, v, meta = estimate(raw, begin)
        if not rolling:
            meta = {key0: x for key0, x in meta.items() if key0.endswith("_age_ms")}
        n = lag * b.MS // b.STEP
        ix = b.past_indices(raw["target_board_ns"], begin, n + b.N, b.delays(queue))
        u = raw["target"][ix, np.arange(16), :6]
        meta.update(
            applied_sha=sha256(u.tobytes()).hexdigest(),
            sample_sha=sha256(ix.tobytes()).hexdigest(),
            origin_ns=int(focus),
            initial_ns=int(begin),
            board_offset_ms=float(c.t - c.edge) / b.MS,
        )
        d = load_trace(folder / b.filename(k))
        check(u[n:].tobytes() == d["u"].tobytes(), "different commands")
        if lag == 0:
            bias = 23
            close(
                d["init"][bias : bias + 3],
                np.r_[v if rolling else np.zeros(2), 0.0],
                "initial velocity mismatch",
            )
            close(
                d["init"][3:7],
                init["quat"] / np.linalg.norm(init["quat"]),
                "initial orientation",
            )
            close(
                d["init"][bias + 3 : bias + 6],
                init["omega"],
                "initial body angular velocity",
            )
        diag, parts, axes = b.stats(mark(k) if rolling else k, c, raw, d, meta)
        match(manifests[i], diag)
        cross += diag["old_series_match"]
        for j, s in enumerate(parts):
            match(windows[i * 5 + j], s)
        for j, s in enumerate(axes):
            match(per[i * 80 + j], s)
        raw_axes = axes[-16:]
        q = parts[-1]
        check(
            q["state_n"] == sum(v["state_n"] for v in parts[:-1])
            and q["imu_n"] == sum(v["imu_n"] for v in parts[:-1]),
            "gaps in brackets",
        )
        for j, axis in enumerate(raw_axes):
            whole = sum(
                parts[p]["state_n"] * axes[p * 16 + j]["rmse"] ** 2 for p in range(4)
            )
            close(
                np.sqrt(whole / q["state_n"]),
                axis["rmse"],
                "inconsistent segmented error",
            )
        all_axes = {r["axis"]: r["rmse"] for r in raw_axes}
        max_axis = lambda subset: max(subset, key=lambda a: a["rmse"])["axis"]
        entry = {
            **q,
            **meta,
            **all_axes,
            "old_grid600_err": diag["grid600_err"],
            "leg_name": max_axis(raw_axes[:12]),
            "wheel_name": max_axis(raw_axes[12:]),
        }
        full[k] = entry
        summary.append(entry)
    check(cross == (0 if rolling else 30), "historical consistency")
    return full, windows


def aggregate(x):
    check(len(x) > 0, "empty group")
    return dict(
        count=len(x),
        **{
            name + "_mae": np.mean([abs(float(u[field])) for u in x])
            for name, field in MEASURES.items()
        },
        max_yaw=max(abs(float(u["yaw_delta_deg"])) for u in x),
        peak_leg=max(float(u["worst_leg"]) for u in x),
        peak_wheel=max(float(u["worst_wheel"]) for u in x),
        clips=sum(int(r["clips"]) for r in x),
        pre_clips=sum(int(r["pre_clips"]) for r in x),
    )


def shifts(items):
    y = np.array([x["yaw_gain"] for x in items])
    return dict(
        total=len(items),
        improved=int((y > 1e-10).sum()),
        worse=int((y < -1e-10).sum()),
        improved_all=sum(r["improved_all"] for r in items),
        average_gain=y.mean(),
        worst_gain=y.min(),
        best_gain=y.max(),
        crossings=sum(r["crosses"] for r in items),
    )


def pair(k, x, y, field, condition):
    return dict(
        **b.identity(k),
        source=x["source"],
        change=field,
        initial=condition,
        **compare(x, y),
    )


def audit():
    raw, cases = b.checked_data()
    base, a = inspect(raw, cases, BASE / "mit_native", False)
    trial, t = inspect(raw, cases, BASE / "mit_velocity", True)
    by_segment = []
    stages = defaultdict(list)
    for name, table in [("zero", a), ("rolling", t)]:
        for x in table:
            stages[(name, x["source"], x["start_ms"], x["end_ms"])].append(x)
    for (name, source, lo, hi), g in stages.items():
        by_segment.append(
            dict(initial=name, source=source, start_ms=lo, end_ms=hi, **aggregate(g))
        )
    pairs = []
    measurements = []
    for k in base:
        tag, mu, q, lag, origin = k
        before, after = base[k], trial[k]
        check(
            before["applied_sha"] == after["applied_sha"]
            and before["sample_sha"] == after["sample_sha"],
            "unequal MIT",
        )
        pairs.append(pair(k, before, after, "velocity", "zero_to_rolling"))
        for law, all_rows in [("zero", base), ("rolling", trial)]:
            z = all_rows[k]
            measurements.append(
                dict(initial=law, **{col: z.get(col, "") for col in after})
            )
            if lag == 200:
                pairs.append(
                    pair(k, all_rows[(tag, mu, q, 0, origin)], z, "preroll", law)
                )
            if q != "nominal":
                pairs.append(
                    pair(
                        k, all_rows[(tag, mu, "nominal", lag, origin)], z, "delay", law
                    )
                )
    grouped = []
    for source in GROUPS:
        for study, cond in (
            ("velocity", "zero_to_rolling"),
            ("preroll", "zero"),
            ("preroll", "rolling"),
            ("delay", "zero"),
            ("delay", "rolling"),
        ):
            v = [
                r
                for r in pairs
                if r["change"] == study
                and r["initial"] == cond
                and r["source"] == source
            ]
            for queue in b.CONDITIONS[1:] if study == "delay" else ["all"]:
                x = [r for r in v if queue == "all" or r["queue"] == queue]
                grouped.append(
                    dict(
                        source=source,
                        change=study,
                        initial=cond,
                        queue=queue,
                        **shifts(x),
                    )
                )
    h = {}
    for tag in b.LABELS:
        record = [r for r in measurements if r["event"] == tag]
        valid = [r for r in record if r["initial"] == "zero"]
        variations = []
        differences = []
        for k, r in base.items():
            name, mu, q, lag, o = k
            if name != tag:
                continue
            if o == "board":
                differences.append(
                    abs(
                        r["yaw_delta_deg"]
                        - base[name, mu, q, lag, "grid"]["yaw_delta_deg"]
                    )
                )
            if lag == 0:
                variations.append(
                    abs(r["yaw_delta_deg"] - base[name, mu, q, 200, o]["yaw_delta_deg"])
                )
        h[tag] = dict(
            count=len(record),
            source=record[0]["source"],
            board_offset_ms=valid[0]["board_offset_ms"],
            max_origin_deg=max(differences),
            max_initial_deg=max(variations),
            min_abs_deg=min(abs(r["yaw_delta_deg"]) for r in valid),
            max_abs_deg=max(abs(r["yaw_delta_deg"]) for r in valid),
        )
    check(
        len(measurements) == 960 and len(pairs) == 1800 and len(by_segment) == 20,
        "coverage",
    )
    result = dict(
        historical=30,
        actions=h,
        intervals=by_segment,
        total=len(measurements),
        axes=76800,
        windows=4800,
        contrasts=len(pairs),
        conditions=grouped,
    )
    return result, dict(
        mit_trials=measurements,
        mit_comparison=pairs,
        mit_effect=grouped,
        mit_segments=by_segment,
    )


if __name__ == "__main__":
    from audit import save

    d, t = audit()
    if len(sys.argv) > 1:
        save(BASE / sys.argv[1], d, t)
    print(d["actions"])
