"""Independent MuJoCo source for simulated P30W captures (no calibration imports)."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "实验/P30W_IMU_运动控制对照/同指令动力学对照"
NAMES = [
    f"{leg}_{part}_joint" for leg in ("FL", "RL", "FR", "RR") for part in ("hip", "thigh", "calf", "foot")
]
# Set before fitting. The two clocks and all step magnitudes differ across sessions.
SCENARIOS = {
    "synthetic_train": [(3, 4.0), (7, -3.2), (3, -3.6), (7, 4.8)],
    "synthetic_holdout": [(7, 2.75), (3, -5.25), (7, -5.5), (3, 3.125)],
}
TRUTH = {"FL_foot_joint": (4, 0.25), "RL_foot_joint": (12, 0.25)}
TRIGGER_MS = 200
DURATION_MS = 410
DT = 0.0005


def integrate(model, joint, amplitude, pose):
    ids = [model.joint(n).id for n in NAMES]
    pos = model.jnt_qposadr[ids]
    vel = model.jnt_dofadr[ids]
    act = [model.actuator("motor_" + n).id for n in NAMES]
    d = mujoco.MjData(model)
    # Simulated robot rests on its back, with free wheels clear of the support surface.
    d.qpos[0:7] = [0, 0, 0.15, 0, 1, 0, 0]
    posture = np.tile([0, 0.4 + pose, -1 + pose, 0], 4)
    d.qpos[pos] = posture
    control = np.zeros((16, 6))
    control[:, 0] = posture
    control[:, 3:6] = [90, 4, 55]
    control[3::4, 3:6] = [0, 1, 15]
    mj_dt_ms = DT * 1000
    delay_ms = TRUTH[NAMES[joint]][0]
    result = {k: [] for k in ("t", "q", "dq", "tau", "issued", "imu")}
    # Establish static support before any recording; resets occur only between marked epochs.
    for step in range(-8000, int(DURATION_MS / mj_dt_ms) + 1):
        ms = step * mj_dt_ms
        u = control.copy()
        u[joint, 2] = amplitude if ms >= TRIGGER_MS + delay_ms else 0
        ref, dref, ff, kp, kd, cap = u.T
        q, dq = d.qpos[pos], d.qvel[vel]
        d.ctrl[act] = np.clip(ff + kp * (ref - q) + kd * (dref - dq), -cap, cap)
        mujoco.mj_step(model, d)
        if step >= 0 and step % 4 == 0:
            # All sensors sampled before this Euler integration step, like q and dq above.
            issued = control.copy()
            if ms >= TRIGGER_MS:
                issued[joint, 2] = amplitude
            acc = d.sensor("body-linear-acceleration").data.copy()
            # Small, declared accelerometer quantization noise prevents artificial frozen-IMU runs.
            acc[2] += 1e-5 * np.sin(ms * 0.7 + pose)
            gyro = d.sensor("body-angular-velocity").data
            quat = d.sensor("body-orientation").data[[1, 2, 3, 0]]
            result["t"].append(int(ms))
            result["q"].append(np.round(q, 6))
            result["dq"].append(np.round(dq, 5))
            result["tau"].append(d.actuator_force[act].copy())
            result["issued"].append(issued)
            result["imu"].append(np.r_[acc, gyro, quat])
    if any(w.number for w in d.warning):
        raise RuntimeError("Unexpected MuJoCo warning")
    return {k: np.asarray(v) for k, v in result.items()}


def main(folder):
    checks = json.loads((ARCHIVE / "model_checks.json").read_text())
    xml = ARCHIVE / "model.xml"
    assert hashlib.sha256(xml.read_bytes()).hexdigest() == checks["generated_model_sha256"]
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert model.opt.timestep == DT
    for name, (_, damping) in TRUTH.items():
        dof = model.joint(name).dofadr[0]
        assert model.dof_damping[dof] == 1
        model.dof_damping[dof] += damping
    for name, releases in SCENARIOS.items():
        session = folder / name
        session.mkdir()
        for i, (joint, amplitude) in enumerate(releases):
            pose = (0.04 if name == "synthetic_holdout" else -0.06) + i * 0.015
            recordings = integrate(model, joint, amplitude, pose)
            np.savez_compressed(session / f"{i:02}.npz", **recordings)
    (folder / "truth.json").write_text(
        json.dumps(
            {
                "source_kind": "synthetic",
                "mujoco_version": mujoco.__version__,
                "model_xml_sha256": checks["generated_model_sha256"],
                "changed_axes": {
                    n: {"delay_ms": d, "extra_damping_nm_s_rad": b} for n, (d, b) in TRUTH.items()
                },
                "unlisted_axes": {"delay_ms": 0, "extra_damping_nm_s_rad": 0},
                "releases": {
                    n: [{"joint": NAMES[j], "effort_nm": a} for j, a in rows] for n, rows in SCENARIOS.items()
                },
                "trigger_after_episode_start_ms": TRIGGER_MS,
                "kernel_step_ms": DT * 1000,
                "initial_support": "Supine, wheels clear of plane, 4 seconds independently settled per episode.",
                "measurement": "q rounded to 1e-6 rad, dq to 1e-5 rad/s. Accelerometer Z includes deterministic 1e-5 m/s² sine.",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
