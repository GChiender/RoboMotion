"""Simulation-only regression. Zero PPO samples. No measured D inputs."""

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import numpy as np
from core_v03.controller import Controller
from core_v01.__main__ import simulate, experiment
from pilot import stats
from dev import HERE, write, freeze, digest


def cases(full):
    for speed in range(1, 11):
        for rate in (0.18, -0.18, 0.36, -0.36):
            yield "arc", (speed * 0.1, 0.0, rate), 5.0
    if full:
        for rate in (
            0.03,
            0.10,
            0.15,
            0.18,
            0.21,
            0.24,
            0.27,
            0.30,
            0.33,
            0.36,
            0.45,
            0.6,
            0.72,
            0.9,
            1.0,
            1.1,
            1.2,
            1.3,
        ):
            for sign in (1.0, -1.0):
                for duration in (3.0, 5.0):
                    yield "spin", (0.0, 0.0, rate * sign), duration


def measure(job):
    folder, stage, index, kind, cmd, duration = job
    out = dict(id=index, kind=kind, cmd=cmd, duration=duration)
    try:
        v = simulate(*experiment("custom", cmd, duration), controller=Controller(stage))
        out.update(stats(v))
        t = np.flatnonzero(v["label"] == "custom")[0]
        err = np.diff(v["saturation"], axis=0, prepend=0)
        out["triggers"] = [
            (int(i - t), int(j), int(err[i, j])) for i, j in np.argwhere(err)[:40]
        ]
        out["stop_xy_m"] = float(np.linalg.norm(v["base"][-1, :2] - v["base"][t, :2]))
        out["end_angle_deg"] = float(np.degrees(v["yaw"][-1] - v["yaw"][t]))
        out["motion_clips"] = int(err[t : t + int(duration * 50)].sum())
        if kind == "arc":
            x, y = v["base"][t + 100 : t + int(duration * 50), :2].T
            a, b, c = np.linalg.lstsq(
                np.c_[2 * x, 2 * y, np.ones_like(x)], x * x + y * y, rcond=None
            )[0]
            out["radius_pct"] = float(
                (np.sqrt(c + a * a + b * b) / abs(cmd[0] / cmd[2]) - 1) * 100
            )
        if out["clips"] or out["stop"][0] >= 0.03 or out["stop"][1] >= 0.06:
            with (folder / (stage + f"-{index}.npz")).open("xb") as f:
                np.savez_compressed(f, **v)
    except Exception as e:
        out["fail"] = str(e)
    return out


def summary(stage, out):
    groups = sorted(set(x["kind"] for x in out))
    for label in groups:
        rows = [r for r in out if r["kind"] == label]
        flags = [
            (r["cmd"], r["duration"], r.get("clips"), r.get("triggers", [None])[:1])
            for r in rows
            if "fail" in r or r["clips"] or r["stop"][0] >= 0.03 or r["stop"][1] >= 0.06
        ]
        print(stage, label, len(rows), "failed", len(flags), flags[:6])
        if label == "arc":
            for velocity in (0.18, 0.36):
                v = [
                    x for x in rows if abs(x["cmd"][2]) == velocity and "fail" not in x
                ]
                if not v:
                    continue
                radii = np.array([abs(z["radius_pct"]) for z in v])
                print(
                    velocity,
                    "rms",
                    np.mean([x["rms"] for x in v], 0).round(4),
                    "radius med/p90/max",
                    np.percentile(radii, [50, 90, 100]).round(2),
                )
        else:
            print(
                "clipped joints",
                Counter(j for r in rows for i, j, n in r.get("triggers", [])),
            )


if __name__ == "__main__":
    folder = HERE / "development" / sys.argv[1]
    allcases = list(cases(sys.argv[2] == "full"))
    stages = sys.argv[3:]
    frozen = freeze(folder, stages)
    for n in ("pilot.py", "stress.py"):
        shutil.copyfile(HERE / n, folder / n)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for key in stages:
            out = list(
                pool.map(
                    measure, [(folder, key, i, *job) for i, job in enumerate(allcases)]
                )
            )
            write(folder / (key + ".json"), out)
            summary(key, out)
    if (
        digest(
            Path(__file__).resolve().parents[2]
            / "Tools/p30w_motion/core_v03/controller.py"
        )
        != frozen["controller.py"]
    ):
        raise ValueError("controller changed")
