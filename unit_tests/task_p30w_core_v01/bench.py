"""Deterministic flat-floor development checks. No independent truth or sensor replay here."""

import argparse, csv, json, hashlib, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import numpy as np
import mujoco
from core_v01 import world
from core_v01.__main__ import experiment, simulate, CASES


def bench(job):
    folder, case, command, seconds = job
    log = simulate(*experiment("custom", command, seconds))
    np.savez_compressed(folder / (case + ".npz"), **log)
    start = 65
    end = start + round(seconds * 50)
    steady = slice(start + 100, end)
    x, y = log["base"][:, :2].T
    h = log["yaw"]
    c, s = np.cos(h[start]), np.sin(h[start])
    dx, dy = x[-1] - x[start], y[-1] - y[start]
    vx, vy, wz = command
    radius = expect = error = fit = ""
    if wz and vx and np.ptp(h[steady]) >= 0.35:
        a, b = x[steady], y[steady]
        matrix = np.column_stack((2 * a, 2 * b, np.ones_like(a)))
        xc, yc, k = np.linalg.lstsq(matrix, a**2 + b**2, rcond=None)[0]
        radius = np.sqrt(k + xc**2 + yc**2)
        fit = np.sqrt(np.mean((np.hypot(a - xc, b - yc) - radius) ** 2))
        expect = abs(vx / wz)
        error = (radius / expect - 1.0) * 100
    d = log["post_final_qvel"]
    settled = np.linalg.norm(d[:3]) < 0.03 and np.linalg.norm(d[3:6]) < 0.06
    return dict(
        case=case,
        vx=vx,
        vy=vy,
        wz=wz,
        request_s=seconds,
        delta_x_m=dx * c + dy * s,
        delta_y_m=-dx * s + dy * c,
        yaw_deg=np.degrees(h[-1] - h[start]),
        min_height_m=log["base"][start:, 2].min(),
        max_tilt_deg=np.degrees(
            np.arccos(np.clip(-log["observation"][start:, 5], -1, 1))
        ).max(),
        peak_abs_wheel_rad_s=abs(log["dq"][:, 12:]).max(),
        max_setpoint_wheel_rad_s=abs(log["mit"][:, 12:, 1]).max(),
        peak_abs_leg_rate_rad_s=abs(log["dq"][:, :12]).max(),
        clipped_axis_steps=log["saturation"][-1].sum(),
        final_rest=bool(settled),
        stop_distance_m=np.hypot(x[-1] - x[end], y[-1] - y[end]),
        theory_m=expect,
        fit_m=radius,
        fit_rms_m=fit,
        radius_delta_percent=error,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    out = cli.parse_args().dest
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(out, k, v, 3.0) for k, v in CASES.items()]
    jobs += [
        (out, f"vy{vy:+.2f}", (0.0, vy, 0.0), 3.0) for vy in (0.01, -0.01, 0.03, -0.03)
    ]
    jobs += [
        (out, f"v{i:02d}_w{w:+.2f}", (i / 10.0, 0.0, w), 5.0)
        for i in range(1, 11)
        for w in [0.0, 0.18, -0.18, 0.36, -0.36]
    ]
    with ProcessPoolExecutor(4) as workers:
        rows = list(workers.map(bench, jobs))
    for start, stop, name in ((0, 12, "maneuvers"), (12, None, "grid")):
        with (out / (name + ".csv")).open("x") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows[start:stop])
    base = Path(world.__file__).parent
    manifest = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        argv=sys.argv,
        version=mujoco.__version__,
        numpy=np.__version__,
        source="simulation_synthetic_commands",
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                *(
                    base / name
                    for name in (
                        "controller.py",
                        "world.py",
                        "__main__.py",
                        "plant.xml",
                        "plant.json",
                    )
                ),
            ]
        },
        trials=len(rows),
        at_rest=sum(r["final_rest"] for r in rows),
        samples_with_torque_clipping=sum(r["clipped_axis_steps"] > 0 for r in rows),
    )
    print(manifest)
    (out / "run.json").write_text(json.dumps(manifest, default=int, indent=2))


if __name__ == "__main__":
    main()
