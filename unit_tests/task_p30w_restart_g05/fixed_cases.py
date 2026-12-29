"""Build paired histories from old case IDs. Raw commands never change."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import csv
import sys
import numpy as np
from support_runs import tl, cd, World, ZERO, metrics, simulate
from restart_join import Join, VARIANTS
from restart_map import shaped
import pauses

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "task_p30w_support_g05"
FAIL = OLD / "carrier_scan" / "failure"


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def schedule(shape, rate, n, gap, sign, m):
    if shape == "smooth":
        z, j, _ = shaped(rate, sign, n, m, gap)
        return z[:j], z[j:], None
    steps = pauses.motion(rate, shape)
    a = [s[2][2] for s in steps[:75] + [steps[75]] * (n - 150) + steps[75:]]
    b = [s[2][2] for s in pauses.motion(rate * sign, shape)]
    return np.r_[a, np.zeros(gap)], np.r_[b, np.zeros(75)], m


def keycase(shape):
    if shape == "step":
        return (shape, -1.3, 150, 36, 1, 150)
    if shape == "smooth":
        return (shape, -1.3, 250, 39, 1, 250)
    raise ValueError(shape)


def warm(name, mu, before):
    w = cd.physical(World(controller=Join(name)), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    for z in before:
        w.step((0.0, 0.0, z))
    return w


def run(job):
    name, shape = job
    before, after, stand = schedule(*keycase(shape))
    w = warm(name, 0.9, before)
    with np.load(FAIL / f"{shape}_carrier_as_is.npz") as old:
        for actual, k in [(before, "before"), (after, "after")]:
            np.testing.assert_array_equal(actual, old[k])
        np.testing.assert_array_equal(w.data.qpos, old["pos"][0])
        np.testing.assert_array_equal(w.data.qvel[:6], old["vel"][0])
        cmd = np.zeros((len(after), 3))
        cmd[:, 2] = after
        outcome, z = simulate(w, cmd, 0.9, True, stand)
        if name == "carrier":
            for field in z:
                np.testing.assert_array_equal(z[field], old[field], err_msg=field)
    np.savez_compressed(OUT / f"{name}_{shape}.npz", **z, before=before, after=after)
    n = len(z["yaw"])
    complete = outcome == "complete"
    speed, rate = map(np.linalg.norm, np.split(w.data.qvel[:6], 2))
    theta = np.rad2deg(np.unwrap(z["yaw"]) - z["yaw"][0])
    target = np.degrees(0.02 * after.sum())
    return dict(
        name=name,
        shape=shape,
        outcome=outcome,
        ticks=n,
        refusal_ms=None if complete else n * 20,
        offset=z["offset"][0] * 360,
        early=z["clips"][:24].sum(),
        spring=w.controller.spring_changes,
        **metrics(z, 0, len(after)),
        stop=int(speed < 0.03 and rate < 0.06) if complete else None,
        angle=np.median(theta[-25:]) if complete else None,
        target_deg=target,
        error=np.median(theta[-25:]) - target if complete else None,
        first480=theta[24] if n > 24 else None,
        yaw_rmse=tl.rms(z["gyro"][:, 2] - after) if complete else None,
    )


if __name__ == "__main__":
    OUT = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=12) as pool:
        records = list(
            pool.map(run, product(sys.argv[2:] or list(VARIANTS), ["step", "smooth"]))
        )
    tl.table(OUT / "fixed.csv", records)
    for r in records:
        print(
            r["name"],
            r["shape"],
            r["outcome"],
            *[
                round(r[k], 3) if r[k] is not None else "-"
                for k in [
                    "early",
                    "clips",
                    "pre",
                    "touch",
                    "peak_tilt_deg",
                    "peak_xy_m",
                    "error",
                    "yaw_rmse",
                ]
            ],
        )
