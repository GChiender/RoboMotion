"""Independent full-axis MuJoCo experiment. Reads MJCF directly; never imports the fitter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from oracle import ARCHIVE, DT, NAMES

MS = 1_000_000
ON_MS, OFF_MS, END_MS, SPACING_MS = 200, 1400, 1610, 6000
CLOCKS = {
    "synthetic_train": dict(board_start=13_000_000_000_000, host_mono_start=12_000_000_000_000,
                            host_unix_start=1_795_000_000_000_000_000),
    "synthetic_holdout": dict(board_start=17_000_000_000_000, host_mono_start=16_000_000_000_000,
                              host_unix_start=1_799_000_000_000_000_000),
}
TRUTH = {n: dict(delay_ms=2 * (i + 1), extra_damping_nm_s_rad=0.25) for i, n in enumerate(NAMES)}


def protocol(split):
    """Prespecified deterministic schedules, differing in order, signs, magnitudes and posture."""
    order = list(range(16)) if split == "synthetic_train" else [11, 4, 14, 1, 8, 3, 12, 6, 15, 0, 10, 5, 13, 2, 9, 7]
    rows = []
    for repeat in range(2):
        for axis in (order if repeat == 0 else order[::-1]):
            wheel = axis % 4 == 3
            if split == "synthetic_train":
                magnitude = (3.75 if wheel else 9) + 0.125 * axis + 0.75 * repeat
                pose = -0.11 + 0.002 * axis + 0.015 * repeat
                sign = 1 if (axis + repeat) % 2 == 0 else -1
            else:
                magnitude = (4.25 if wheel else 11.25) + 0.125 * axis + 0.5 * repeat
                pose = 0.045 + 0.002 * axis + 0.018 * repeat
                sign = -1 if (axis + repeat) % 2 == 0 else 1
            rows.append(dict(joint=NAMES[axis], effort_nm=sign * magnitude, posture_offset_rad=pose))
    return rows


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def experiment(job):
    folder, split, segment, plan, xml = job
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert model.opt.timestep == DT and model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
    ids = [model.joint(n).id for n in NAMES]
    qi, vi = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    ai = np.array([model.actuator("motor_" + n).id for n in NAMES])
    np.testing.assert_equal(model.dof_damping[vi], np.ones(16))
    model.dof_damping[vi] += [TRUTH[n]["extra_damping_nm_s_rad"] for n in NAMES]
    data = mujoco.MjData(model)
    data.qpos[:7] = [0, 0, 0.15, 0, 1, 0, 0]
    posture = plan["posture_offset_rad"]
    ref = np.tile([0, 0.4 + posture, -1 + posture, 0], 4)
    data.qpos[qi] = ref
    kp, kd, cap = np.tile([90., 90., 90., 24.], 4), np.tile([4., 4., 4., 1.], 4), np.tile([55., 55., 55., 15.], 4)
    command = np.column_stack((ref, np.zeros((16, 2)), kp, kd, cap))
    axis = NAMES.index(plan["joint"])
    amp = plan["effort_nm"]
    step_ns = round(DT * 1e9)
    latency = TRUTH[plan["joint"]]["delay_ms"] * MS // step_ns
    start, stop = ON_MS * MS // step_ns, OFF_MS * MS // step_ns
    settle = 4_000_000_000 // step_ns
    board = CLOCKS[split]["board_start"] + (segment - 1) * SPACING_MS * MS
    rows = {k: [] for k in ("t", "q", "dq", "tau", "issued", "imu")}
    # Delay the feedforward input to the torque law. Every other MIT field is
    # constant from well before the recording, so delaying those fields is identical.
    delayed = {}
    active = previous_issued = 0.0
    edges = []
    for tick in range(-settle, END_MS * MS // step_ns + 1):
        q, dq = data.qpos[qi], data.qvel[vi]
        published = amp if start <= tick < stop else 0.0
        if published != previous_issued:
            delayed[tick + latency] = (tick, published)
        previous_issued = published
        changed = delayed.pop(tick, None)
        old = active
        if changed is not None:
            issued_tick, active = changed
        feedback = kp * (ref - q) - kd * dq
        input_torque = feedback.copy()
        input_torque[axis] += active
        data.ctrl[ai] = np.clip(input_torque, -cap, cap)
        if tick >= 0 and tick % (2 * MS // step_ns) == 0:
            # Explicitly evaluate every sensor and torque at q(t),dq(t),u(t).
            # Only after copying the pre-integration observations do we advance time.
            mujoco.mj_forward(model, data)
            ms = tick * step_ns // MS
            assert abs(data.time - ((tick + settle) * DT)) < 1e-9
            command[axis, 2] = published
            acc = data.sensor("body-linear-acceleration").data.copy()
            acc[2] += 1e-5 * np.sin(ms * 0.7 + posture)
            rows["imu"].append(np.r_[acc, data.sensor("body-angular-velocity").data,
                                      data.sensor("body-orientation").data[[1, 2, 3, 0]]])
            rows["issued"].append(command.copy())
            rows["t"].append(ms)
            rows["q"].append(np.round(q, 6))
            rows["dq"].append(np.round(dq, 5))
            rows["tau"].append(data.actuator_force[ai].copy())
            if changed is not None:
                edges.append(dict(
                    segment=segment, joint=plan["joint"], phase="on" if active else "off",
                    effort_nm=active, previous_effort_nm=old, posture_offset_rad=posture,
                    issued_board_ns=board + issued_tick * step_ns,
                    applied_board_ns=board + tick * step_ns, mujoco_time_s=float(data.time),
                    q_before_integration_rad=float(q[axis]), dq_before_integration_rad_s=float(dq[axis]),
                    pd_nm=float(feedback[axis]), ctrl_nm=float(data.ctrl[ai[axis]]),
                    actuator_force_nm=float(data.actuator_force[ai[axis]]),
                ))
        if tick < END_MS * MS // step_ns:
            mujoco.mj_step(model, data)
    if len(edges) != 2 or delayed or any(w.number for w in data.warning):
        raise RuntimeError(f"Unexpected plant state for {split}/{segment}")
    np.savez(folder / split / f"{segment:06}.npz", **rows)
    return split, edges


def main(stage):
    hashes = json.loads((ARCHIVE / "model_checks.json").read_text())
    xml = ARCHIVE / "model.xml"
    model_hash = hashlib.sha256(xml.read_bytes()).hexdigest()
    assert model_hash == hashes["generated_model_sha256"]
    schedule = {name: protocol(name) for name in CLOCKS}
    releases = {split: [] for split in CLOCKS}
    jobs = []
    for split, episodes in schedule.items():
        (stage / split).mkdir()
        jobs.extend((stage, split, i, plan, xml) for i, plan in enumerate(episodes, 1))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for split, edges in pool.map(experiment, jobs):
            releases[split].extend(edges)
    truth = dict(source_kind="synthetic", mujoco_version=mujoco.__version__, model_xml_sha256=model_hash,
                 model_path=str(xml), changed_axes=TRUTH, clocks_ns=CLOCKS, releases=releases, schedule=schedule,
                 schedule_sha256=hashlib.sha256(encode_json(schedule)).hexdigest(),
                 oracle_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 kernel_step_ms=DT*1000, epoch_spacing_ms=SPACING_MS, episode_duration_ms=END_MS,
                 pulse_on_ms=ON_MS, pulse_off_ms=OFF_MS, settling_ms=4000,
                 initial_support="Supine freely floating body, settled under gravity on a plane per episode.",
                 control="Passive damping +0.25 N·m·s/rad on every motor against XML nominal 1.0. "
                         "Feedforward edges independently travel through a per-axis delay queue; all other "
                         "MIT fields are constant per episode. q/dq feedback is current when computing torque.",
                 measurement="Before advancing Euler state at t, set delayed torque, call mj_forward, "
                             "sample q, dq, actuator force and IMU at t. q/dq rounded to 1e-6/1e-5. "
                             "Accelerometer Z includes deterministic 1e-5 m/s² dither.")
    (stage / "truth.json").write_bytes(encode_json(truth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    main(parser.parse_args().stage)
