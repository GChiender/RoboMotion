#!/usr/bin/env python3
"""Run a time-aligned P30W URDF kinematic replay entirely from local files."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


LEGS = ("FL", "RL", "FR", "RR")
JOINTS = [f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf", "foot")]
IMU_FIELDS = "ax ay az wx wy wz qx qy qz qw".split()
TARGET_FIELDS = "position velocity effort stiffness damping max_effort heart".split()


def load_urdf(path):
    # Geometry in this comparison uses the collision cylinders, not the decorative meshes.
    root = ET.parse(path).getroot()
    if root.tag != "robot":
        raise ValueError("Expected a P30W robot URDF")
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    extension = root.find("mujoco")
    if extension is None:
        extension = ET.SubElement(root, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    compiler.set("fusestatic", "false")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.gravity[:] = (0.0, 0.0, -9.80665)
    if set(model.joint(i).name for i in range(model.njnt)) != set(JOINTS):
        raise ValueError("URDF must contain the 16 expected P30W joints")
    if not np.all(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError("P30W logical joint feedback must map to hinge joints")
    return model


def field_order(fields, expected, label):
    names = fields.tolist()
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError(f"{label}: expected {len(expected)} unique names {expected}")
    return [names.index(name) for name in expected]


def urdf_wheel_ids(model):
    wheels = []
    for leg in LEGS:
        link = model.body(leg + "_foot").id
        candidates = np.where(
            (model.geom_bodyid == link) & (model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER)
        )[0]
        if len(candidates) != 1:
            raise ValueError(f"{leg}_foot needs exactly one cylindrical wheel collision geometry")
        wheels.append(int(candidates[0]))
    return np.asarray(wheels)


def load_chunk(path):
    with np.load(path, allow_pickle=False) as source:
        order = field_order(source["joint_names"], JOINTS, "joint_names")
        target_order = field_order(source["target_fields"], TARGET_FIELDS, "target_fields")
        imu_order = field_order(source["imu_fields"], IMU_FIELDS, "imu_fields")
        n = len(source["send_ns"])
        if not n:
            raise ValueError(f"Empty prepared chunk: {path}")
        chunk = {}
        shapes = {
            "q": (16,),
            "dq": (16,),
            "tau": (16,),
            "err_num": (16,),
            "target": (16, 7),
            "imu": (10,),
            "cmd": (3,),
            "send_ns": (),
            "mono_ns": (),
            "sequence_start": (),
            "imu_valid": (),
            "target_valid": (),
            "cmd_valid": (),
        }
        for key, shape in shapes.items():
            array = source[key]
            if array.shape != (n, *shape):
                raise ValueError(f"{path.name}: invalid {key} shape {array.shape}")
            if key in ("q", "dq", "tau", "err_num", "target"):
                array = array[:, order]
            if key == "target":
                array = array[:, :, target_order]
            if key == "imu":
                array = array[:, imu_order]
            chunk[key] = array
        for key in ("joint_observation_valid", "motion_valid"):
            if key in source:
                chunk[key] = source[key]
                if chunk[key].shape != (n,):
                    raise ValueError(f"{key} needs one value per joint frame")
        chunk.setdefault("joint_observation_valid", np.ones(n, dtype=bool))
        chunk.setdefault("motion_valid", chunk["imu_valid"] & chunk["target_valid"])
        for key in (
            "sequence_start",
            "imu_valid",
            "target_valid",
            "cmd_valid",
            "joint_observation_valid",
            "motion_valid",
        ):
            if chunk[key].dtype != np.bool_:
                raise ValueError(f"{key} needs Boolean values")
        # Blackout semantics are additive. Older NPZs lack an explicit
        # joint mask and follow their original per-stream validity masks.
        for key in ("imu_valid", "target_valid", "cmd_valid"):
            chunk[key] = chunk[key] & chunk["joint_observation_valid"]
        chunk["motion_valid"] = chunk["motion_valid"] & chunk["imu_valid"] & chunk["target_valid"]
        for key in ("send_ns", "mono_ns"):
            if chunk[key].dtype != np.int64 or (chunk[key] <= 0).any():
                raise ValueError(f"{key} needs positive int64 nanoseconds")
        for key in ("q", "dq", "tau", "imu", "target", "cmd"):
            mask = chunk["joint_observation_valid"] if key in ("q", "dq", "tau") else chunk[key + "_valid"]
            selected = chunk[key][mask]
            if not np.isfinite(selected).all():
                raise ValueError(f"{key} has non-finite valid values")
        return chunk, int(source["run_id"]) if "run_id" in source else None


def sequence_ids(chunk, previous, run):
    starts = chunk["sequence_start"].copy()
    send, mono = chunk["send_ns"], chunk["mono_ns"]
    seq, last_run, last_send, last_mono = previous
    if seq == 0 or run != last_run:
        starts[0] = True
    backwards = (send <= np.r_[last_send, send[:-1]]) | (mono < np.r_[last_mono, mono[:-1]])
    if np.any(backwards & ~starts):
        raise ValueError("Unmarked clock regression inside a prepared sequence")
    ids = seq + np.cumsum(starts)
    return ids, (int(ids[-1]), run, send[-1], mono[-1])


def wheel_trajectories(model, data, addresses, wheels, angles, valid):
    xyz = np.full((len(angles), 4, 3), np.nan)
    base = model.body("base_link").id
    for row in np.flatnonzero(valid):
        data.qpos[addresses] = angles[row]
        mujoco.mj_kinematics(model, data)
        xyz[row] = (data.geom_xpos[wheels] - data.xpos[base]) @ data.xmat[base].reshape(3, 3)
    return xyz


def compare_chunk(model, data, addresses, wheels, c):
    position_enabled = c["target_valid"][:, None] & (c["target"][:, :, 3] > 0)
    velocity_enabled = c["target_valid"][:, None] & (c["target"][:, :, 4] > 0)
    position_diff = np.where(position_enabled, c["target"][:, :, 0] - c["q"], np.nan)
    velocity_diff = np.where(velocity_enabled, c["target"][:, :, 1] - c["dq"], np.nan)
    # Axes with inactive position gains are held at the observed position for the reference pose.
    reference_angles = np.where(position_enabled, c["target"][:, :, 0], c["q"])
    fk = wheel_trajectories(model, data, addresses, wheels, c["q"], c["joint_observation_valid"])
    target_fk = wheel_trajectories(
        model, data, addresses, wheels, reference_angles, position_enabled.any(axis=1)
    )

    imu = c["imu"]
    norms = np.linalg.norm(imu[:, 6:10], axis=1)
    oriented = c["imu_valid"] & (np.abs(norms - 1) < 0.05)
    up = np.full((len(imu), 3), np.nan)
    if oriented.any():
        x, y, z, w = (imu[oriented, 6:10] / norms[oriented, None]).T
        up[oriented] = np.column_stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    gravity = up * np.linalg.norm(model.opt.gravity)
    return dict(
        wheel_fk_base_m=fk,
        wheel_target_base_m=target_fk,
        q_target_minus_feedback_rad=position_diff,
        dq_target_minus_feedback_rad_s=velocity_diff,
        imu_orientation_valid=oriented,
        gravity_only_m_s2=gravity,
        gravity_residual_m_s2=imu[:, :3] - gravity,
    )


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(prepared, output, urdf):
    prepared, output, urdf = map(Path, (prepared, output, urdf))
    files = sorted((prepared / "segments").glob("[0-9]*.npz"))
    if not files:
        raise ValueError("No prepared segments/*.npz to replay")
    model = load_urdf(urdf)
    data = mujoco.MjData(model)
    addresses = [model.jnt_qposadr[model.joint(name).id] for name in JOINTS]
    wheels = urdf_wheel_ids(model)
    # Exclusive directory reservation also guards concurrent runs. summary.json is the completion record.
    output.mkdir(parents=True, exist_ok=False)
    (output / "segments").mkdir()
    counts = np.zeros((2, 16), dtype=np.int64)
    squares = np.zeros((2, 16))
    maxima = np.zeros((2, 16))
    gravity_square = 0.0
    gravity_count = 0
    result = dict(
        rows=0,
        valid_joint_rows=0,
        valid_imu_rows=0,
        valid_target_rows=0,
        valid_se2_rows=0,
        joint_fault_rows=0,
        paired_rows=0,
        chunks=0,
    )
    previous = (0, None, 0, 0)
    with (output / "chunks.csv").open("x", newline="") as index:
        catalog = csv.writer(index)
        catalog.writerow(
            [
                "chunk",
                "input_sha256",
                "rows",
                "first_board_ns",
                "last_board_ns",
                "first_sequence",
                "last_sequence",
            ]
        )
        for file in files:
            c, run = load_chunk(file)
            ids, previous = sequence_ids(c, previous, run)
            arr = compare_chunk(model, data, addresses, wheels, c)
            for i, key in enumerate(("q_target_minus_feedback_rad", "dq_target_minus_feedback_rad_s")):
                diff = arr[key]
                counts[i] += np.isfinite(diff).sum(axis=0)
                squares[i] += np.nansum(diff**2, axis=0)
                maxima[i] = np.maximum(maxima[i], np.max(np.nan_to_num(np.abs(diff)), axis=0))
            valid = arr["imu_orientation_valid"]
            gravity_square += float(np.sum(arr["gravity_residual_m_s2"][valid] ** 2))
            gravity_count += int(valid.sum())
            result["rows"] += len(ids)
            result["chunks"] += 1
            result["valid_joint_rows"] += int(c["joint_observation_valid"].sum())
            result["valid_imu_rows"] += int(c["imu_valid"].sum())
            result["valid_target_rows"] += int(c["target_valid"].sum())
            result["valid_se2_rows"] += int(c["cmd_valid"].sum())
            result["paired_rows"] += int(c["motion_valid"].sum())
            result["joint_fault_rows"] += int(np.any(c["err_num"] != 0, axis=1).sum())
            np.savez_compressed(
                output / "segments" / file.name,
                **c,
                **arr,
                sequence_id=ids,
                joint_names=JOINTS,
                wheel_names=LEGS,
                target_fields=TARGET_FIELDS,
                imu_fields=IMU_FIELDS,
            )
            catalog.writerow(
                [file.name, file_digest(file), len(ids), c["send_ns"][0], c["send_ns"][-1], ids[0], ids[-1]]
            )
    with (output / "joint_metrics.csv").open("x", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(
            [
                "joint",
                "position_valid_rows",
                "position_rmse_rad",
                "position_max_abs_rad",
                "velocity_valid_rows",
                "velocity_rmse_rad_s",
                "velocity_max_abs_rad_s",
            ]
        )
        for j, name in enumerate(JOINTS):
            row = [name]
            for i in (0, 1):
                count = counts[i, j]
                row.extend(
                    [
                        count,
                        float(np.sqrt(squares[i, j] / count)) if count else "",
                        float(maxima[i, j]) if count else "",
                    ]
                )
            table.writerow(row)
    result.update(
        sequences=previous[0],
        urdf=str(urdf.resolve()),
        urdf_sha256=file_digest(urdf),
        mujoco_version=mujoco.__version__,
        gravity_valid_rows=gravity_count,
        gravity_residual_vector_rms_m_s2=float(np.sqrt(gravity_square / gravity_count))
        if gravity_count
        else None,
        coverage=(
            "no_aligned_imu_and_mit"
            if not result["paired_rows"]
            else "full"
            if result["paired_rows"] == result["rows"]
            else "partial"
        ),
        feedback="Measured q in radians drives URDF forward kinematics. Wheel collision centres in base_link, metres.",
        command="Timestamp-aligned published MIT fields. Positive stiffness/damping gate position/velocity errors. "
        "Reference FK replaces only active position targets; other axes use feedback. Raw targets and gains are retained.",
        imu_reference="World-up specific force rotated by measured xyzw orientation, assuming sensor to reference axes coincide. "
        "Residual includes translational acceleration, attitude error and noise; shared attitude is not independent truth.",
        weighting="Statistics are per aligned joint frame, including reused IMU/target observations. Rows with motor errors are flagged in err_num.",
        scope="Kinematic replay; no contact integration, encoder-to-physical calibration or dynamic policy validation.",
    )
    tmp = output / "summary.partial"
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    os.replace(tmp, output / "summary.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--urdf", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.prepared, args.output, args.urdf)
    # The local ROS workstation has Matplotlib in the system Python installation,
    # while MuJoCo lives in p30-sim2sim. Run each in its native environment.
    renderer = Path(__file__).with_name("plot_replay.py")
    interpreter = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    subprocess.run([interpreter, "-IB", str(renderer), str(args.output)], check=True)
    print(
        f"{result['rows']} joint frames, {result['sequences']} sequences, "
        f"{result['paired_rows']} with both IMU and MIT. {args.output / 'summary.json'}"
    )


if __name__ == "__main__":
    main()
