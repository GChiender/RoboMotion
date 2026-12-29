"""Offline paired comparison. One simulation after one observed initialization per window."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import csv
import json
import sys
import numpy as np
import mujoco
from core_v01 import real, world
from core_v01.__main__ import REAL, simulate, experiment, CASES
from core_v02.controller import Controller
from core_v02 import controller

TASK = Path(__file__).resolve().parent
OLD = TASK.parent / "task_p30w_core_v01"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def table(f, rows):
    with f.open("x") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def wobble(a, y):
    """Remove DC then project onto sine and cosine. Same steady windows for all."""
    stats = []
    for lo, hi in a["edges_ns"]:
        keep = (a["board_ns"] >= lo + 10**9) & (a["board_ns"] < hi - 10**9)
        v = y[keep]
        t = np.arange(len(v)) * 0.02
        ang = 2 * np.pi * 1.9 * t
        m = np.column_stack([np.ones_like(t), np.cos(ang), np.sin(ang)])
        beta = np.linalg.lstsq(m, v, rcond=None)[0]
        stats.append(
            dict(
                n=len(v),
                mean=float(v.mean()),
                std=float(v.std()),
                amp_1_9=float(np.hypot(*beta[1:])),
            )
        )
    return stats


def assess(a, z, turn):
    if turn:
        return real.score(a, z)
    heading = real.yaw(z[:, [4, 5, 6, 3]])
    actual = real.yaw(a["imu"][:, 6:10])
    start = a["board_ns"].searchsorted(a["onset_ns"])
    error = np.degrees(heading - heading[start] - actual + actual[start])
    c, s = np.cos(heading[start]), np.sin(heading[start])
    dx, dy = z[-1, :2] - z[start, :2]
    e = real.rms(
        np.column_stack(
            [z[:, 10:22] - a["state"][:, :12, 0], z[:, 38:] - a["state"][:, 12:, 1]]
        )
    )
    return dict(
        yaw_rmse_deg=float(real.rms(error)),
        sim_dx_m=dx * c + dy * s,
        sim_dy_m=-dx * s + dy * c,
        worst_leg_rad=max(e[:12]),
        worst_wheel_rad_s=max(e[12:]),
        leg_q_wheel_dq_rmse=e.tolist(),
        gyro_xyz_rmse_rad_s=real.rms(z[:, 7:10] - a["imu"][:, 3:6]).tolist(),
    )


def replay(job):
    out, case = job
    turn = case in REAL
    folder = OLD / ("real" if turn else "translate") / "v01"
    k = REAL.get(case, case)
    f = folder / (k + ".npz")
    score = json.loads((folder / "metrics.json").read_text())
    assert digest(f) == (
        score["pairs"][k]["trace_sha256"] if turn else score["rows"][k]["sha256"]
    )
    with np.load(f) as fields:
        a = dict(fields)
    steps = [(case, "walk", v) for v in a["u"]]
    initial = real.observed_initial(a)
    result = {"ticks": len(steps), "origin_sha256": digest(f)}
    # Input contains no future poses. Check the old trajectory to establish parity.
    for key, ctrl in [("v01", world.Controller()), ("v02", Controller())]:
        l = simulate(steps, initial, controller=ctrl)
        z = np.column_stack((l["base"], l["velocity"][:, 3:], l["q"], l["dq"]))
        if key == "v01":
            np.testing.assert_array_equal(z, a["observed_sim" if turn else "sim"])
        else:
            np.savez_compressed(out / (case + ".npz"), **l)
        r = assess(a, z, turn)
        r["per_axis_clipped"] = l["saturation"][-1].tolist()
        r["clips"] = sum(r["per_axis_clipped"])
        r["rear"] = sum(r["per_axis_clipped"][2:4])
        r["max_sim_xy_m"] = float(np.linalg.norm(z[:, :2], axis=1).max())
        r["max_wheel_request"] = float(abs(l["mit"][:, 12:, 1]).max())
        if turn:
            r["wobble"] = wobble(a, z[:, 9])
        result[key] = r
    if turn:
        result["measured"] = wobble(a, a["imu"][:, 5])
        result["factory"] = wobble(a, a["factory_sim"][:, 9])
    return result


def flat(job):
    out, case, cmd, sec = job
    steps, initial = experiment("custom", cmd, sec)
    l = simulate(steps, initial, controller=Controller())
    np.savez_compressed(out / (case + ".npz"), **l)
    start = 65
    steady = slice(start + 100, start + int(sec * 50))
    a = l["yaw"][start]
    x, y = l["base"][:, :2].T
    dx, dy = x[-1] - x[start], y[-1] - y[start]
    u, v, r = cmd
    radius = delta = ""
    if u and r and sec == 5 and np.ptp(l["yaw"][steady]) >= 0.35:
        s, t = x[steady], y[steady]
        h, k, m = np.linalg.lstsq(
            np.column_stack((2 * s, 2 * t, np.ones_like(s))), s * s + t * t, rcond=None
        )[0]
        radius = np.sqrt(m + h * h + k * k)
        delta = (radius / abs(u / r) - 1) * 100
    final = l["post_final_qvel"]
    return dict(
        case=case,
        vx=u,
        vy=v,
        wz=r,
        request_s=sec,
        delta_x_m=dx * np.cos(a) + dy * np.sin(a),
        delta_y_m=-dx * np.sin(a) + dy * np.cos(a),
        yaw_deg=np.degrees(l["yaw"][-1] - a),
        clipped_axis_steps=l["saturation"][-1].sum(),
        peak_tilt_deg=np.degrees(
            np.arccos(np.clip(-l["observation"][:, 5], -1, 1))
        ).max(),
        final_rest=bool(
            np.linalg.norm(final[:3]) < 0.03 and np.linalg.norm(final[3:6]) < 0.06
        ),
        fit_m=radius,
        radius_delta_percent=delta,
    )


def files():
    base = Path(world.__file__).parent
    items = [
        Path(__file__),
        Path(controller.__file__),
        *(
            base / k
            for k in (
                "controller.py",
                "world.py",
                "__main__.py",
                "plant.json",
                "plant.xml",
                "real.py",
            )
        ),
    ]
    return {str(i.relative_to(TASK.parents[1])): digest(i) for i in items}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 11))
    args = parser.parse_args()
    out = args.out
    hashes = files()
    out.mkdir(parents=True, exist_ok=False)
    cases = [*REAL, *[f"B{i:02d}" for i in range(1, 9)]]
    flat_jobs = [(out, k, v, 3.0) for k, v in CASES.items()]
    flat_jobs += [
        (out, f"vy{v:+.2f}", (0.0, v, 0.0), 3.0) for v in (0.01, -0.01, 0.03, -0.03)
    ]
    flat_jobs += [
        (out, f"v{i:02d}_w{w:+.2f}", (i / 10.0, 0.0, w), 5.0)
        for i in range(1, 11)
        for w in (0.0, 0.18, -0.18, 0.36, -0.36)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = dict(
            zip(cases, pool.map(replay, [(out, k) for k in cases]), strict=True)
        )
        (out / "replay.json").write_text(json.dumps(rows, indent=2))
        for k, row in rows.items():
            print(
                k,
                *[
                    [
                        round(r[m], 5)
                        for m in [
                            "yaw_rmse_deg",
                            "worst_leg_rad",
                            "worst_wheel_rad_s",
                            "clips",
                            "rear",
                            "max_sim_xy_m",
                        ]
                    ]
                    + [round(r["gyro_xyz_rmse_rad_s"][2], 5)]
                    for r in (row["v01"], row["v02"])
                ],
                flush=True,
            )
        table(
            out / "axes.csv",
            [
                dict(
                    case=k,
                    axis=axis,
                    unit="rad" if j < 12 else "rad/s",
                    **{s: row[s]["leg_q_wheel_dq_rmse"][j] for s in ("v01", "v02")},
                )
                for k, row in rows.items()
                for j, axis in enumerate(world.NAMES)
            ],
        )
        table(
            out / "turns.csv",
            [
                dict(case=case, version=ver, **st)
                for name in REAL
                for ver in ("measured", "factory", "v01", "v02")
                for case, st in zip(
                    name.split("-"),
                    rows[name][ver]
                    if ver in ("measured", "factory")
                    else rows[name][ver]["wobble"],
                )
            ],
        )
        flat_rows = list(pool.map(flat, flat_jobs))
    table(out / "flat.csv", flat_rows)
    errors = [
        abs(x["radius_delta_percent"])
        for x in flat_rows
        if x["radius_delta_percent"] != ""
    ]
    print(
        "flat",
        len(flat_rows),
        sum(r["final_rest"] for r in flat_rows),
        sum(r["clipped_axis_steps"] > 0 for r in flat_rows),
        "arcs",
        len(errors),
        np.median(errors),
        max(errors),
    )
    if hashes != files():
        raise RuntimeError("Source changed")
    (out / "run.json").write_text(
        json.dumps(
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                argv=sys.argv,
                mujoco=mujoco.__version__,
                numpy=np.__version__,
                source=hashes,
                files={f.name: digest(f) for f in out.iterdir()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
