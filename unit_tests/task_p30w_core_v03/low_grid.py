"""Deterministic low-speed grid and frozen C-session diagnostic."""

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from core_v01.__main__ import simulate, experiment
from core_v03 import slow_turn, braking
from core_v03.controller import TURNS, YAW_CAP
from validation import HERE, need, write, read, digest, save, table, utc
import recheck
import rhythm
from native import rms
import slow_check

FREQ = tuple(sorted([k / 100.0 for k in range(3, 37, 3)] + [0.10]))
FILES = [
    Path(slow_turn.__file__),
    Path(__file__).resolve(),
    HERE / "test_low.py",
    HERE / "低速节律扩展.md",
    HERE / "rhythm.py",
    HERE / "slow_check.py",
]


def measure(job):
    root, stage, w, sec = job
    record = dict(model=stage, w=w, seconds=sec)
    cls = slow_turn.Controller if stage == "new" else braking.Controller
    try:
        z = simulate(*experiment("custom", (0.0, 0.0, w), float(sec)), controller=cls())
        k = np.flatnonzero(z["label"] == "custom")
        g = z["velocity"][k + 1, 5]
        speed, rate = [
            float(np.linalg.norm(y)) for y in np.split(z["post_final_qvel"][:6], 2)
        ]
        record.update(
            gyro_rmse=rms(g - z["accepted"][k, 2]),
            mean_wz=float(g[len(k) // 2 :].mean()),
            sigma=float(g[len(k) // 2 :].std()),
            reached_half=bool(np.sign(w) * g[len(k) // 2 :].mean() >= abs(w) * 0.5),
            angle_deg=float(np.degrees(z["yaw"][-1] - z["yaw"][k[0]])),
            clips=int(z["saturation"][-1].sum()),
            xy=float(np.linalg.norm(z["base"][:, :2], axis=1).max()),
            speed=speed,
            rate=rate,
            peak_tilt=float(
                np.degrees(np.arccos(np.clip(-z["observation"][:, 5], -1, 1))).max()
            ),
            wheel_hits=int((abs(z["mit"][:, 12:, 1]) >= 15).sum()),
        )
        record["ok"] = bool(record["clips"] == 0 and rate < 0.06 and speed < 0.03)
        if sec == 18:
            f = TURNS[int(np.sign(w))][0] * np.sqrt(abs(w) / YAW_CAP)
            record["spectral"] = rhythm.measure(z, w, f)
        if not record["ok"] or sec == 18:
            path = root / f"{stage}_{w}_{sec}.npz"
            record["trace"] = save(path, z)
    except Exception as exc:
        record.update(ok=False, error=str(exc))
    return record


def identity():
    return {p.name: digest(p) for p in FILES}


def inspect(rows):
    for stage in ("old", "new"):
        group = [r for r in rows if r["model"] == stage]
        bad = [
            (r["w"], r["seconds"], r.get("error"), r.get("clips"))
            for r in group
            if not r["ok"]
        ]
        print(stage, "bad", bad[:12])
        for n in [3, 5, 18]:
            items = [r for r in group if r["seconds"] == n and "error" not in r]
            print(
                n,
                "slow <50%",
                [r["w"] for r in items if not r["reached_half"]],
                "mean gyro",
                round(float(np.mean([r["gyro_rmse"] for r in items])), 4),
                "worst gyro/xy/tilt",
                [
                    (
                        k,
                        round(max(r[k] for r in items), 4),
                        max(items, key=lambda r: r[k])["w"],
                    )
                    for k in ("gyro_rmse", "xy", "peak_tilt")
                ],
            )
            if n == 18:
                for r in items:
                    if abs(r["w"]) == 0.18:
                        print(
                            r["w"],
                            *[
                                round(r["spectral"][k], 5)
                                for k in (
                                    "measured",
                                    "alternating",
                                    "primary",
                                    "period",
                                    "twice",
                                    "speed",
                                    "ripple",
                                    "xy",
                                )
                            ],
                        )


def run(folder):
    rhythm.verify()
    folder.mkdir(exist_ok=False)
    for p in FILES:
        shutil.copyfile(p, folder / p.name)
    write(folder / "run.json", dict(start=utc(), source=identity(), training_samples=0))
    params = list(
        product(
            [folder], ("old", "new"), [v * s for v in FREQ for s in (1, -1)], (3, 5, 18)
        )
    )
    with ProcessPoolExecutor(10) as pool:
        rows = list(pool.map(measure, params))
    need(identity() == read(folder / "run.json")["source"], "version changed")
    write(folder / "grid.json", rows)
    cols = [k for k in rows[0] if k not in ("trace", "spectral", "error")] + ["error"]
    table(folder / "慢转分档.csv", [{k: r.get(k) for k in cols} for r in rows])
    inspect(rows)
    write(
        folder / "index.json",
        dict(
            end=utc(),
            count=len(rows),
            files={p.name: digest(p) for p in folder.iterdir()},
        ),
    )


def supplemental(path):
    need(identity() == read(path / "run.json")["source"], "wrong source")
    # Single low-speed controller check using the original C diagnostics. The
    # original script also verifies all records and the measured command clock.
    z = recheck.private("slow_check")
    z.Clock = z.Controller = slow_turn.Controller
    out = []
    dest = path / "aborted"
    dest.mkdir(exist_ok=False)
    for k in slow_check.tm.C:
        _, r, v = z.check(k)
        item = r[-1]
        item["model"] = "v033"
        out.append(item)
        print(
            k,
            *[
                round(item[j], 5)
                for j in (
                    "sim_hz",
                    "gyro_sim",
                    "leg",
                    "wheel",
                    "relative_deg",
                    "clips",
                    "rate",
                )
            ],
        )
        save(
            dest / (k + ".npz"),
            {
                key.replace("v032", "v033"): val
                for key, val in v.items()
                if not key.startswith(("v02", "v031"))
            },
        )
    write(dest / "scores.json", out)
    write(
        dest / "index.json",
        dict(
            utc=utc(),
            count=4,
            accepted_trials=0,
            training_samples=0,
            files={p.name: digest(p) for p in dest.iterdir()},
        ),
    )


def verify(path):
    need(identity() == read(path / "run.json")["source"], "changed controller")
    for folder in [path, path / "aborted"]:
        for name, sha in read(folder / "index.json")["files"].items():
            need(digest(folder / name) == sha, name)
    return read(path / "grid.json")


if __name__ == "__main__":
    stage, name = sys.argv[1:]
    need(name.isalnum() and name.startswith("slow"), "folder")
    folder = HERE / "development" / name
    if stage == "grid":
        run(folder)
    elif stage == "C":
        supplemental(folder)
    elif stage == "verify":
        inspect(verify(folder))
