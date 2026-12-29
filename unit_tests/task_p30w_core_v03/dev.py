"""Offline development and ablations. Never opens the second pair."""

import sys
import json
import shutil
import traceback
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
from core_v01.__main__ import simulate
from core_v01.real import observed_initial
from core_v03 import controller
from signals import HERE, digest, recording, summarize, reference


def write(path, d):
    with path.open("x") as f:
        json.dump(d, f, ensure_ascii=False, allow_nan=False, indent=2)


def trial(job):
    out, stage = job
    d = recording("first")
    steps = [("fit", "walk", u) for u in d["u"]]
    try:
        v = simulate(
            steps, observed_initial(d), controller=controller.Controller(stage)
        )
        if stage == "old":
            base = reference("first")
            for key in ("q", "dq", "base", "velocity", "mit", "saturation"):
                np.testing.assert_array_equal(v[key], base[key])
        with (out / (stage + ".npz")).open("xb") as f:
            np.savez_compressed(f, **v)
        stats = summarize(d, v)
    except Exception:
        stats = {"failed": traceback.format_exc()}
    write(out / (stage + ".json"), stats)
    return stage, stats


def describe(stage, x):
    if "failed" in x:
        print(stage, x["failed"][-160:])
        return
    print(
        stage,
        "yaw°/gyro/tilt°/xy/clip/stop",
        *[
            round(f, 4)
            for f in (
                x["yaw_rmse_deg"],
                x["gyro_xyz_rmse_rad_s"][2],
                x["tilt_rmse_deg"],
                x["peak_xy"],
                x["clips"],
                x["end_rate"],
            )
        ],
    )
    for w in x["windows"]:
        print(
            *[
                round(a, 4)
                for a in [
                    w["hz_diff"],
                    w["phase"]["relative_deg"],
                    w["phase"]["absolute_deg"],
                    w["leg"],
                    w["wheel_mae_mean"],
                    w["wheel_cmd_rmse"],
                    w["wheel"],
                    w["wheel_worst"],
                    w["cmd_mean"][14],
                    w["mean_wz"],
                    w["ripple"],
                ]
            ]
        )


def freeze(out, stages):
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for src in [
        Path(controller.__file__),
        Path(controller.__file__).with_name("wave.json"),
        HERE / "signals.py",
        HERE / "dev.py",
        HERE / "build.py",
        HERE / "trim.py",
        Path(controller.__file__).with_name("odometry.py"),
        Path(controller.__file__).with_name("trim.json"),
    ]:
        files[src.name] = digest(src)
        shutil.copyfile(src, out / src.name)
    write(
        out / "run.json",
        dict(
            started=datetime.now(timezone.utc).isoformat(),
            versions=[mujoco.__version__, np.__version__],
            files=files,
            args=sys.argv,
            stages=stages,
        ),
    )
    return files


if __name__ == "__main__":
    folder = HERE / "development" / sys.argv[1]
    stages = sys.argv[2:] or ["old", "clock", "leg_only", "wheel_only", "full"]
    frozen = freeze(folder, stages)
    with ProcessPoolExecutor(min(len(stages), 6)) as pool:
        for key, value in pool.map(trial, [(folder, s) for s in stages]):
            describe(key, value)
    if digest(Path(controller.__file__)) != frozen["controller.py"]:
        raise ValueError("controller changed")
    write(
        folder / "finished.json",
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            hashes={f.name: digest(f) for f in folder.iterdir()},
        ),
    )
