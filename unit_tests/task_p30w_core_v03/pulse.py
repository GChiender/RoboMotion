"""Offline balanced test of pulse width, direction and shaping. No policy updates."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
from core_v01 import real
from core_v01.__main__ import simulate, ZERO
from core_v01.controller import DT
from core_v03 import settling, transient
from validation import HERE, need, read, utc, digest, write, save, table
import assess
import transient_check as tc

FOLDER = HERE / "development/pulse01"
SHAPES = ("direct", "filtered")
RATES = [v * i for v in (0.45, 0.72, 0.9, 1.1, 1.2, 1.3) for i in (1, -1)]
MODELS = dict(v035=settling.Controller, v036=transient.Controller)
CASES = list(product(SHAPES, RATES, range(1, 51), MODELS))


def signal(shape, w, n):
    need(shape in SHAPES and 1 <= n <= 50 and w in RATES, "invalid pulse")
    v = np.r_[np.full(n, w), np.zeros(18)]
    return v if shape == "direct" else real.drive_filter(v / 1.3, 1.3, 0.2)


def trial(job):
    shape, w, n, version = job
    u = signal(shape, w, n)
    steps = (
        [("warm", "stand", ZERO)] * 65
        + [("pulse", "walk", (0.0, 0.0, v)) for v in u]
        + [("stop", "stand", ZERO)] * 75
    )
    ctl = MODELS[version]()
    v = simulate(steps, {}, controller=ctl)
    speed, rate = [
        float(np.linalg.norm(s)) for s in np.split(v["post_final_qvel"][:6], 2)
    ]
    ctrl = v["mit"][:, 12:, 1]
    tilt = np.arccos(np.clip(-v["observation"][:, 5], -1, 1))
    target = float(np.degrees(DT * v["accepted"][:, 2].sum()))
    a = np.degrees(v["yaw"] - v["yaw"][65])
    settled = float(np.median(a[-25:]))
    r = dict(
        shape=shape,
        w=w,
        ticks=n,
        version=version,
        triggers=int(getattr(ctl, "short_hits", 0)),
        target_deg=target,
        settled_deg=settled,
        error_deg=settled - target,
        opposite=bool(target * settled < 0),
        speed=speed,
        rate=rate,
        stop=speed < 0.03 and rate < 0.06,
        clips=int(v["saturation"][-1].sum()),
        wheel_limits=int((abs(ctrl) >= 15.0).sum()),
        xy_max=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
        tilt_deg=float(np.degrees(tilt).max()),
    )
    if r["clips"] or not r["stop"]:
        r["trace"] = save(FOLDER / f"{shape}-{w}-{n}-{version}.npz", v)
    return r


def stats(rows):
    err = [abs(r["error_deg"]) for r in rows]
    worst = rows[int(np.argmax(err))]
    opp = [abs(r["settled_deg"]) for r in rows if r["opposite"]]
    return dict(
        trials=len(rows),
        active=sum(bool(r["triggers"]) for r in rows),
        mae=float(np.mean(err)),
        max_abs=max(err),
        worst=[worst[k] for k in ("shape", "w", "ticks")],
        opposite=len(opp),
        max_opposite=max(opp, default=0.0),
        stop_issues=sum(not r["stop"] for r in rows),
        clip_cases=sum(bool(r["clips"]) for r in rows),
        clips=sum(r["clips"] for r in rows),
        wheel_limit_cases=sum(bool(r["wheel_limits"]) for r in rows),
        wheel_limits=sum(r["wheel_limits"] for r in rows),
        max_xy=max(r["xy_max"] for r in rows),
        max_tilt=max(r["tilt_deg"] for r in rows),
    )


def summarize(rows):
    need(
        [(r["shape"], r["w"], r["ticks"], r["version"]) for r in rows] == CASES,
        "case order or set",
    )
    results = {}
    for shape in ("all", *SHAPES):
        items = [r for r in rows if shape == "all" or r["shape"] == shape]
        a, b = items[::2], items[1::2]
        pairs = list(zip(a, b, strict=True))
        need(
            all(r["target_deg"] == s["target_deg"] for r, s in pairs), "changed command"
        )
        d = [abs(s["error_deg"]) - abs(r["error_deg"]) for r, s in pairs]
        results[shape] = dict(
            v035=stats(a),
            v036=stats(b),
            lower=sum(i < 0 for i in d),
            higher=sum(i > 0 for i in d),
            same=d.count(0.0),
            largest_increase=max(d),
            new_failure=sum(
                bool((s["clips"] and not r["clips"]) or (r["stop"] and not s["stop"]))
                for r, s in pairs
            ),
            new_opposite=sum(s["opposite"] and not r["opposite"] for r, s in pairs),
        )
    return results


def pins():
    files = [
        Path(__file__).resolve(),
        HERE / "test_pulse.py",
        tc.ROOT / "run.json",
        HERE / "development/brake03/run.json",
        HERE / "短脉冲复核.md",
        HERE / "timing/index.json",
    ]
    return {str(p.relative_to(HERE)): digest(p) for p in files}


def run():
    tc.config().high().check(tc.ROOT)
    FOLDER.mkdir(exist_ok=False)
    inputs = pins()
    write(FOLDER / "start.json", dict(utc=utc(), inputs=inputs, training_samples=0))
    rows = []
    with ProcessPoolExecutor(10) as p:
        for r in p.map(trial, CASES, chunksize=4):
            rows.append(r)
            if len(rows) % 400 == 0:
                print(
                    len(rows),
                    "results",
                    sum(bool(z["clips"]) or not z["stop"] for z in rows),
                    "issues",
                    flush=True,
                )
    need(inputs == pins(), "sources")
    tc.config().high().check(tc.ROOT)
    write(FOLDER / "rows.json", rows)
    table(FOLDER / "短转矩阵.csv", [dict(r, trace=r.get("trace", "")) for r in rows])
    write(FOLDER / "summary.json", summarize(rows))
    write(
        FOLDER / "index.json",
        dict(end=utc(), files={p.name: digest(p) for p in FOLDER.iterdir()}),
    )


def verify():
    tc.config().high().check(tc.ROOT)
    need(read(FOLDER / "start.json")["inputs"] == pins(), "pulse inputs")
    assess.evidence(FOLDER, read(FOLDER / "index.json")["files"])
    report = summarize(read(FOLDER / "rows.json"))
    need(report == read(FOLDER / "summary.json"), "pulse outcomes")
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        run()
    print(verify()["all"])
