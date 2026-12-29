"""Bounded analytic checks on synthetic velocities. No PPO sampling or updates."""

from concurrent.futures import ProcessPoolExecutor
import sys
import shutil
from pathlib import Path
import numpy as np

from core_v01.__main__ import simulate, experiment
from core_v03.controller import Controller
from dev import freeze, write, digest, HERE

CASES = [
    (v, 0.0, s * w) for v in (0.1, 0.3, 0.2, 0.4) for w in (0.18,) for s in (1, -1)
]
CASES += [(v, 0.0, s * 0.36) for v in (0.0, 0.4) for s in (1, -1)]
CASES += [(0.0, 0.0, s * w) for w in (0.18, 0.72, 1.3) for s in (1, -1)]


def stats(v):
    k = np.flatnonzero(v["label"] == "custom") + 1
    a, b, c, d = v["base"][k, 3:].T
    x, y, z = v["velocity"][k, :3].T
    body = np.column_stack(
        (
            (1 - 2 * (c * c + d * d)) * x
            + 2 * (b * c + a * d) * y
            + 2 * (b * d - a * c) * z,
            2 * (b * c - a * d) * x
            + (1 - 2 * (b * b + d * d)) * y
            + 2 * (c * d + a * b) * z,
            v["velocity"][k, 5],
        )
    )
    error = body - v["accepted"][k - 1]
    stop = v["post_final_qvel"]
    return dict(
        cmd=v["command"][k[0] - 1].tolist(),
        rms=np.sqrt(np.mean(error**2, axis=0)).tolist(),
        wobble=float(np.std(error[75:, 2])),
        bias=error[75:].mean(0).tolist(),
        xy=float(np.linalg.norm(v["base"][:, :2], axis=1).max()),
        clips=int(v["saturation"][-1].sum()),
        stop=[float(np.linalg.norm(u)) for u in (stop[:3], stop[3:6])],
        tilt=float(
            np.degrees(np.arccos(np.clip(-v["observation"][:, 5], -1, 1))).max()
        ),
        wheel_limit=int((abs(v["mit"][:, 12:, 1]) >= 15).sum()),
    )


def run(job):
    folder, stage, j, cmd = job
    try:
        out = simulate(*experiment("custom", cmd, 3.0), controller=Controller(stage))
        result = stats(out)
    except Exception as e:
        result = {"fail": str(e)}
    write(folder / f"{stage}-{j:02d}.json", result)
    return result


def summary(out):
    for stage, rows in out.items():
        failures = [j for j, z in enumerate(rows) if "fail" in z]
        if failures:
            print(stage, "failed", failures)
            continue
        values = []
        for k in (slice(8), slice(8, 12), slice(12, 14), slice(14, 16), slice(16, 18)):
            data = rows[k]
            values.append(
                [
                    round(u, 4)
                    for u in [
                        np.mean([r["rms"][2] for r in data]),
                        max(r["rms"][2] for r in data),
                        max(r["xy"] for r in data if not r["cmd"][0])
                        if any(not r["cmd"][0] for r in data)
                        else np.mean([r["rms"][0] for r in data]),
                        sum(r["clips"] for r in data),
                    ]
                ]
            )
        print(
            stage,
            *values,
            "stop err",
            sum(max(r["stop"][0] / 0.03, r["stop"][1] / 0.06) >= 1 for r in rows),
        )


if __name__ == "__main__":
    folder = HERE / "development" / sys.argv[1]
    stages = sys.argv[2:]
    frozen = freeze(folder, stages)
    shutil.copyfile(__file__, folder / "pilot.py")
    with ProcessPoolExecutor(max_workers=8) as pool:
        result = iter(
            pool.map(
                run,
                [(folder, z, j, cmd) for z in stages for j, cmd in enumerate(CASES)],
            )
        )
        output = {key: [next(result) for _ in CASES] for key in stages}
    write(folder / "summary.json", output)
    if (
        digest(
            Path(__file__).resolve().parents[2]
            / "Tools/p30w_motion/core_v03/controller.py"
        )
        != frozen["controller.py"]
    ):
        raise ValueError("controller changed")
    summary(output)
