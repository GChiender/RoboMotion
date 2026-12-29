"""Offline timing sensitivity. No refitting, phase matching, training or device I/O."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import sys
import numpy as np

from core_v01 import real
from core_v01.__main__ import simulate
from core_v02.controller import Controller as Old
from core_v03.continuous import Controller as Clock
from core_v03.settling import Controller
from signals import (
    HERE,
    PAIRS,
    NAMES,
    recording,
    reference,
    digest,
    need,
    summarize,
    dominant,
    phase_delta,
)
from validation import read, write, utc, table, save
from native import dense, rms, common
import assess
import gate

FOLDER = HERE / "timing"
METADATA = real.MEASURED.parent / "动作目录.json"
STRIDE = 20_000_000
PHYSICS = 500_000
OFFSETS = range(0, STRIDE, PHYSICS)
SOURCES = (
    Path(__file__).resolve(),
    HERE / "test_clock_audit.py",
    HERE / "release/index.json",
    METADATA,
    real.MEASURED,
    HERE / "时钟复核.md",
)


def manifest():
    return {p.name: digest(p) for p in SOURCES}


def raw():
    return real.checked(real.MEASURED, real.SHA)


def quality():
    titles = read(METADATA)
    a = raw()
    source = []
    for i, row in enumerate(titles[3:7]):
        np.testing.assert_array_equal(
            row["command_intervals"][0]["board_ns"], a["turn_command_board_ns"][i]
        )
        source.append(
            dict(label=row["name"], status=row["strict_export"], issues=row["issues"])
        )
    pairs = []
    for i, (key, name) in enumerate(PAIRS.items()):
        inputs, report = real.window(a, i)
        saved = recording(key)
        for k, v in inputs.items():
            np.testing.assert_array_equal(v, saved[k])
        streams = ["imu", "state", "target"]
        pairs.append(
            dict(
                pair=name,
                streams=report,
                over20=sum(len(report[k]["host_over_20ms_board_ns"]) for k in streams),
            )
        )
    return dict(session=real.SESSION, source=source, pairs=pairs)


def drive(a, t, age):
    need(0 <= age < STRIDE and np.all(np.diff(t) == STRIDE), "noncausal replay")
    at = a["cmd_board_ns"]
    i = real.prior(at, t - age)
    need(np.max(t - age - at[i]) <= 1.0e6 * real.MAX_MS["cmd"], "stale requests")
    v = a["cmd"][i].copy()
    need(not v[:, :2].any(), "mixed motion")
    v[:, 2] = real.drive_filter(v[:, 2], 1.3, 0.2)
    return v


def measured(a, t):
    order = [list(a["joint_names"]).index(k) for k in NAMES]
    data = {}
    for k in ("imu", "target", "state"):
        clock = a[k + "_board_ns"]
        idx = real.prior(clock, t)
        sl = slice(idx[0], idx[-1] + 1)
        real.check_clock(clock[sl], k)
        real.check_values(a[k][sl], k)
        need(max(t - clock[idx]) <= real.MAX_MS[k] * 1.0e6, "age")
        data[k] = a[k][idx] if k == "imu" else a[k][idx][:, order]
    return data


def transient():
    a = raw()
    entry = read(METADATA)[1]
    need(entry["strict_export"] == "exported", "short status")
    lo, hi = entry["command_intervals"][0]["board_ns"]
    need(0 < hi - lo < 2.0e9, "too long for transient")
    ts = np.arange(lo - 200_000_000, hi + 1_500_000_000, STRIDE, dtype=np.int64)
    d = measured(a, ts)
    u = drive(a, ts, 0)
    need(u[:, 2].max() > 0 and u[:, 2].min() == 0, "short is not left")
    angle = real.yaw(d["imu"][:, 6:10])
    angles = np.degrees(angle - angle[0])
    gains = np.unique(d["target"][:, :12, 5]).tolist()
    detail = dict(
        label=entry["name"],
        request_s=(hi - lo) * 1.0e-9,
        frames=len(ts),
        cadence_eligible=False,
        effort_limits_recorded=gains,
        real_final_deg=float(np.median(angles[-25:])),
        real_peak_rate=float(np.max(d["imu"][:, 5])),
        models=[],
    )
    data = dict(
        t=(ts - lo) * 1.0e-9,
        measured_deg=angles,
        measured_gyro=d["imu"][:, 5],
        cmd=u,
        q=d["state"][:, :12, 0],
        wheel=d["state"][:, 12:, 1],
    )
    for label, controller in (("v02", Old), ("v031", Clock), ("v035", Controller)):
        v = simulate(
            [("D02", "walk", cmd) for cmd in u],
            real.observed_initial(d),
            controller=controller(),
        )
        sim = np.degrees(v["yaw"] - v["yaw"][0])
        detail["models"].append(
            dict(
                version=label,
                effort_limits_sim=np.unique(v["mit"][:, :12, 5]).tolist(),
                clips=int(v["saturation"][-1].sum()),
                yaw_rmse=rms(sim - angles),
                last_deg=float(np.median(sim[-25:])),
                final_error_deg=float(np.median(sim[-25:] - angles[-25:])),
                peak_rate=float(np.max(v["velocity"][:, 5])),
                leg=rms(v["q"][:, :12] - data["q"]),
                wheel=rms(v["dq"][:, 12:] - data["wheel"]),
                gyro=rms(v["velocity"][:, 5] - data["measured_gyro"]),
                speed=float(np.linalg.norm(v["post_final_qvel"][:3])),
                rate=float(np.linalg.norm(v["post_final_qvel"][3:6])),
            )
        )
        data[label + "_yaw"] = sim
        data[label + "_gyro"] = v["velocity"][:, 5]
    return detail, data


def delayed(job):
    key, age = job
    a = raw()
    d = recording(key)
    u = drive(a, d["board_ns"], age)
    changed = int(np.count_nonzero(np.any(u != d["u"], axis=1)))
    d["u"] = u
    seq = [(PAIRS[key], "walk", cmd) for cmd in u]
    out = []
    old = None
    for tag, cls in (("v02", Old), ("v035", Controller)):
        v = simulate(seq, real.observed_initial(d), controller=cls())
        if not age:
            original = reference(key) if tag == "v02" else assess.candidate(key)
            for k in original:
                np.testing.assert_array_equal(v[k], original[k])
        if old is None:
            old = v
        for name in ("t_ns", "accepted", "command", "axes"):
            np.testing.assert_array_equal(v[name], old[name])
        for name in ("q", "dq", "velocity", "base"):
            np.testing.assert_array_equal(v[name][0], old[name][0])
        s = summarize(d, v)
        for label, m in zip(PAIRS[key].split("-"), s["windows"], strict=True):
            out.append(record(tag, label, age, "command", m, changed, s))
    return out


def record(version, label, age, kind, m, changed, s):
    return dict(
        version=version,
        window=label,
        ms=age * 1.0e-6,
        source=kind,
        n=m["n"],
        hz_diff=m["hz_diff"],
        relative_deg=m["phase"]["relative_deg"],
        absolute_deg=m["phase"]["absolute_deg"],
        offset_deg=common(m["phase"]["phase_deg"])["offset_deg"],
        wheel_mae_mean=m["wheel_mae_mean"],
        wheel=m["wheel"],
        leg=m["leg"],
        gyro_z=m["rate_rmse"][2],
        modified_command_ticks=changed,
        pair_yaw_rmse=s["yaw_rmse_deg"],
        pair_clips=s["clips"],
        pair_stop_ok=gate.healthy(s),
    )


def decimate(job):
    key, version = job
    a = raw()
    d = recording(key)
    v, cls = (
        (reference(key), Old)
        if version == "v02"
        else (assess.candidate(key), Controller)
    )
    logs = dense(d, v, cls)
    s = summarize(d, v)
    out = []
    for age in OFFSETS:
        times = d["board_ns"] + age
        z = measured(a, times)
        pred = logs[age // PHYSICS : len(times) * 40 : 40]
        for label, (lo, hi) in zip(PAIRS[key].split("-"), d["edges_ns"], strict=True):
            mask = (times >= lo + 10**9) & (times < hi - 10**9)
            t = (times[mask] - lo) * 1.0e-9
            y = z["state"][mask, :12, 0]
            x = pred[mask, :12]
            f0, f1 = dominant(t, y), dominant(t, x)
            diff = v["mit"][mask, 12:, 1] - z["target"][mask, 12:, 1]
            m = dict(
                n=len(t),
                hz_diff=abs(f1 - f0),
                phase=phase_delta(t, y, x, f0, f1),
                wheel_mae_mean=float(abs(diff.mean(0)).mean()),
                wheel=rms(pred[mask, 12:16] - z["state"][mask, 12:, 1]),
                leg=rms(x - y),
                rate_rmse=real.rms(pred[mask, 16:] - z["imu"][mask, 3:6]),
            )
            out.append(record(version, label, age, "readout", m, 0, s))
    return out


def summaries(rows):
    report = []
    expected = read(HERE / "release/report.json")["windows"]
    for kind, window in product(("readout", "command"), assess.LABELS):
        out = {}
        for tag in ("v02", "v035"):
            group = [
                r
                for r in rows
                if r["version"] == tag and r["window"] == window and r["source"] == kind
            ]
            group.sort(key=lambda r: r["ms"])
            need(
                len(group) == 40
                and [r["ms"] for r in group] == [x / 1.0e6 for x in OFFSETS],
                "missing phase",
            )
            ref = next(
                r for r in expected if r["version"] == tag and r["window"] == window
            )
            for k in assess.TEST:
                np.testing.assert_allclose(
                    group[0][k], ref[k], rtol=1.0e-10, atol=1.0e-10
                )
            out[tag] = group
        new, old = out["v035"], out["v02"]
        fields = [
            "hz_diff",
            "relative_deg",
            "absolute_deg",
            "offset_deg",
            "wheel_mae_mean",
            "wheel",
            "leg",
            "gyro_z",
            "pair_yaw_rmse",
        ]
        m = {k: [min(r[k] for r in new), max(r[k] for r in new)] for k in fields}
        worse = {
            k: [r["ms"] for r, v in zip(new, old, strict=True) if not r[k] < v[k]]
            for k in assess.TEST
        }
        report.append(
            dict(
                source=kind,
                window=window,
                spans=m,
                not_lower=worse,
                issues=sum(len(r) for r in worse.values()),
                stop_or_clips=[r["ms"] for r in new if not r["pair_stop_ok"]],
            )
        )
    return report


def run():
    FOLDER.mkdir(exist_ok=False)
    pins = manifest()
    write(FOLDER / "start.json", dict(utc=utc(), inputs=pins, training_samples=0))
    q = quality()
    short, trace = transient()
    write(FOLDER / "source.json", q)
    write(FOLDER / "D02.json", short)
    save(FOLDER / "D02.npz", trace)
    with ProcessPoolExecutor(10) as p:
        outcomes = list(p.map(decimate, product(PAIRS, ("v02", "v035"))))
        print("readout", sum(map(len, outcomes)), flush=True)
        for block in p.map(delayed, product(PAIRS, OFFSETS)):
            outcomes.append(block)
    rows = [r for group in outcomes for r in group]
    need(manifest() == pins and len(rows) == 640, "unexpected trials")
    report = summaries(rows)
    table(FOLDER / "时钟偏移.csv", rows)
    write(FOLDER / "rows.json", rows)
    write(FOLDER / "summary.json", report)
    write(
        FOLDER / "index.json",
        dict(utc=utc(), files={f.name: digest(f) for f in FOLDER.iterdir()}),
    )
    return report


def verify():
    assess.evidence(FOLDER, read(FOLDER / "index.json")["files"])
    need(
        manifest() == read(FOLDER / "start.json")["inputs"]
        and quality() == read(FOLDER / "source.json"),
        "clock inputs",
    )
    detail, raw = transient()
    need(detail == read(FOLDER / "D02.json"), "short metrics")
    with np.load(FOLDER / "D02.npz", allow_pickle=False) as a:
        for k, v in raw.items():
            np.testing.assert_array_equal(v, a[k])
    rows = read(FOLDER / "rows.json")
    report = summaries(rows)
    need(report == read(FOLDER / "summary.json"), "phase sweep")
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    for r in verify():
        print(
            r["source"],
            r["window"],
            r["issues"],
            len(r["stop_or_clips"]),
            [round(v, 3) for v in r["spans"]["offset_deg"]],
        )
