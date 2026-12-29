"""Four historical turns on one continuous board clock. No training, no robot I/O."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from core_v01 import real
from core_v01.__main__ import simulate
from native import common, rms
from signals import NAMES, recording, check, scores, reference
from validation import HERE, need, read, write, save, digest, table, utc
import clock_audit as ca
import assess
import gate

OUT = HERE / "chain"
CUT = 1217
MODELS = {
    "v02": ca.Old,
    "v031": ca.Clock,
    "v035": ca.Controller,
    "stand": ca.Controller,
    "tail02": ca.Old,
    "tail035": ca.Controller,
}


def stand_ticks(u):
    seen = False
    count = 0
    marks = []
    for i, v in enumerate(u):
        if np.any(v):
            seen = True
            count = 0
        elif seen:
            count += 1
            if count == 75:
                marks.append(i)
    return marks


def source(age):
    need(age in ca.OFFSETS, "invalid age")
    a = ca.raw()
    first, second = recording("first"), recording("second")
    start = first["board_ns"][0]
    need(second["board_ns"][0] - start == CUT * ca.STRIDE + 6845, "timeline changed")
    t = start + ca.STRIDE * np.arange(CUT + len(second["board_ns"]), dtype=np.int64)
    d = ca.measured(a, t)
    u = ca.drive(a, t, age)
    ci = real.prior(a["cmd_board_ns"], t - age)
    d.update(
        u=u,
        board_ns=t,
        edges_ns=a["turn_command_board_ns"],
        axis_names=np.array(NAMES),
        request=a["cmd"][ci],
        requested_ns=a["cmd_board_ns"][ci],
    )
    for key in ("imu", "state", "target"):
        time = a[key + "_board_ns"]
        d[key + "_ns"] = time[real.prior(time, t)]
    check(d)
    need(np.all(t - d["requested_ns"] >= age), "future command")
    if not age:
        for k in ("u", "board_ns", "target", "state", "imu"):
            np.testing.assert_array_equal(first[k], d[k][: len(first[k])])
    return d


def tail(d):
    z = {k: v[CUT:] if k not in ("axis_names", "edges_ns") else v for k, v in d.items()}
    z["edges_ns"] = z["edges_ns"][2:]
    check(z)
    return z


def metrics(d, v, name, age, mark):
    yaw = real.yaw(d["imu"][:, 6:10])
    delta = np.degrees((v["yaw"] - v["yaw"][0]) - (yaw - yaw[0]))
    speed, rate = [
        float(np.linalg.norm(z)) for z in np.split(v["post_final_qvel"][:6], 2)
    ]
    run = dict(
        version=name,
        ms=age / 1e6,
        stand_tick=mark,
        n=len(yaw),
        clips=int(v["saturation"][-1].sum()),
        wheel_limits=int((abs(v["mit"][:, 12:, 1]) >= 15).sum()),
        end_speed=speed,
        end_rate=rate,
        yaw_rmse=rms(delta),
        last_deg=float(np.median(delta[-25:])),
        peak_xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
    )
    run["healthy"] = gate.healthy(run)
    rows = []
    for label, m in zip(
        assess.LABELS[-len(d["edges_ns"]) :], scores(d, v), strict=True
    ):
        need(m["phase"]["pairs"] == 66, "leg phases")
        rows.append(
            dict(
                version=name,
                ms=age / 1e6,
                window=label,
                n=m["n"],
                hz_diff=m["hz_diff"],
                relative_deg=m["phase"]["relative_deg"],
                absolute_deg=m["phase"]["absolute_deg"],
                offset_deg=common(m["phase"]["phase_deg"])["offset_deg"],
                wheel_mae_mean=m["wheel_mae_mean"],
                leg=m["leg"],
                wheel=m["wheel"],
                gyro_z=m["rate_rmse"][2],
                worst_wheel=m["wheel_worst"],
                worst_leg=m["leg_worst"],
            )
        )
    return run, rows


def compare(x, y, n):
    for k in (
        "command",
        "accepted",
        "base",
        "velocity",
        "q",
        "dq",
        "mit",
        "observation",
        "saturation",
    ):
        np.testing.assert_array_equal(x[k][:n], y[k][:n])


def run_age(age, store=False):
    d = source(age)
    p = tail(d)
    marks = stand_ticks(d["u"])
    need(
        len(marks) == 1
        and marks[0] < CUT
        and d["board_ns"][marks[0]] > d["edges_ns"][1, 1],
        "stand timing",
    )
    ref = recording("second")
    other = ca.drive(ca.raw(), ref["board_ns"], age)
    info = dict(
        ms=age / 1e6,
        stand_tick=marks[0],
        different_tail_ticks=int((p["u"] != other).any(axis=1).sum()),
        leading=int(np.flatnonzero(p["u"][:, 2])[0])
        - int(np.flatnonzero(other[:, 2])[0]),
    )
    if store and age == 0:
        save(OUT / "board.npz", d)
    runs, rows = [], []
    for name, cls in MODELS.items():
        data = p if name.startswith("tail") else d
        mark = marks[0] if name == "stand" else None
        seq = [
            ("D", "stand" if i == mark else "walk", v) for i, v in enumerate(data["u"])
        ]
        v = simulate(seq, real.observed_initial(data), controller=cls())
        if name == "v02":
            whole = v
        if name == "tail02":
            part = v
        np.testing.assert_array_equal(
            v["accepted"], (part if data is p else whole)["accepted"]
        )
        if data is p:
            np.testing.assert_array_equal(v["accepted"], whole["accepted"][CUT:])
        if name == "v035":
            loaded = v
        if name == "stand":
            compare(loaded, v, CUT + int(np.flatnonzero(p["u"][:, 2])[0]) + 1)
        if not age and name in ("v035", "v02"):
            orig = reference("first") if name == "v02" else assess.candidate("first")
            compare(orig, v, len(orig["base"]))
        run, wins = metrics(data, v, name, age, mark)
        if store and not age:
            save(OUT / (name + ".npz"), v)
        runs.append(run)
        rows.extend(wins)
    return info, runs, rows


def summarize(groups):
    need(len(groups) == 40, "clock coverage")
    flat = []
    for age, (info, runs, rows) in zip(ca.OFFSETS, groups, strict=True):
        need(
            info["ms"] == age / 1e6 and [r["version"] for r in runs] == list(MODELS),
            "runs",
        )
        need(
            len(rows) == 20 and all(r["ms"] == info["ms"] for r in runs + rows),
            "windows",
        )
        for row in rows:
            name = row["version"]
            old = "tail02" if name.startswith("tail") else "v02"
            control = [
                r for r in rows if r["window"] == row["window"] and r["version"] == old
            ]
            need(len(control) == 1 and control[0]["n"] == row["n"], "control")
            fails = (
                []
                if name == old
                else [k for k in assess.TEST if not 0 <= row[k] < control[0][k]]
            )
            flat.append(dict(**row, against=old, miss=",".join(fails)))
    summary = {}
    for name in MODELS:
        trials = [r for _, runs, _ in groups for r in runs if r["version"] == name]
        windows = {}
        for label in assess.LABELS[-2:] if name.startswith("tail") else assess.LABELS:
            rows = [r for r in flat if r["version"] == name and r["window"] == label]
            need(len(rows) == 40, "coverage")
            windows[label] = dict(
                nominal=rows[0],
                not_lower={
                    k: sum(k in r["miss"].split(",") for r in rows) for k in assess.TEST
                },
                span={
                    k: [min(r[k] for r in rows), max(r[k] for r in rows)]
                    for k in (*assess.TEST, "offset_deg", "absolute_deg")
                },
            )
        summary[name] = dict(
            nominal=trials[0],
            unhealthy=sum(not r["healthy"] for r in trials),
            wheel_limit_cases=sum(bool(r["wheel_limits"]) for r in trials),
            windows=windows,
        )
    return summary, flat


def pins():
    return {
        str(p.relative_to(HERE)): digest(p)
        for p in (
            Path(__file__).resolve(),
            HERE / "test_long_chain.py",
            HERE / "四段连续复核.md",
            HERE / "reading/2612.08572v1.pdf",
            HERE / "timing/index.json",
            HERE / "release/index.json",
        )
    }


def run():
    OUT.mkdir(exist_ok=False)
    inputs = pins()
    write(OUT / "start.json", dict(utc=utc(), inputs=inputs, training_samples=0))
    groups = [run_age(0, True)]
    print("nominal", groups[0][0], flush=True)
    for row in groups[0][2]:
        if row["window"] in ("D06", "D07"):
            print(
                row["version"],
                row["window"],
                *[round(row[k], 4) for k in ("offset_deg", "leg", "wheel")],
                flush=True,
            )
    with ProcessPoolExecutor(10) as pool:
        for result in pool.map(run_age, list(ca.OFFSETS)[1:]):
            groups.append(result)
            if len(groups) % 10 == 0:
                print(len(groups), "ages", flush=True)
    summary, rows = summarize(groups)
    need(pins() == inputs, "inputs changed")
    write(OUT / "groups.json", groups)
    write(OUT / "summary.json", summary)
    table(OUT / "四段连续.csv", rows)
    table(OUT / "停稳与累计偏航.csv", [r for _, runs, _ in groups for r in runs])
    table(OUT / "采样时刻.csv", [i for i, _, _ in groups])
    write(
        OUT / "index.json",
        dict(end=utc(), files={f.name: digest(f) for f in OUT.iterdir()}),
    )


def verify():
    assess.evidence(OUT, read(OUT / "index.json")["files"])
    need(pins() == read(OUT / "start.json")["inputs"], "chain source")
    groups = read(OUT / "groups.json")
    summary, _ = summarize(groups)
    need(summary == read(OUT / "summary.json"), "aggregate")
    d = source(0)
    with np.load(OUT / "board.npz") as z:
        for k in d:
            np.testing.assert_array_equal(d[k], z[k])
    for name in MODELS:
        with np.load(OUT / (name + ".npz")) as z:
            run, rows = metrics(
                tail(d) if name.startswith("tail") else d,
                z,
                name,
                0,
                groups[0][0]["stand_tick"] if name == "stand" else None,
            )
            expected = [r for r in groups[0][2] if r["version"] == name]
            need(
                summary[name]["nominal"] == run and rows == expected, "nominal metrics"
            )
    return summary


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    for k, v in verify().items():
        print(
            k,
            v["unhealthy"],
            v["wheel_limit_cases"],
            {
                w: i["not_lower"]
                for w, i in v["windows"].items()
                if any(i["not_lower"].values())
            },
        )
