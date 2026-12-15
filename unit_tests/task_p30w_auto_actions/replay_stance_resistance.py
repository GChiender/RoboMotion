"""Offline sensitivity of a free-base same-MIT replay to unmeasured joint dry friction."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from replay_right_ground import Action, digest, dynamics, euler


# Exploratory magnitudes in joint-side Nm. The wheel-only and leg-only runs
# distinguish rolling resistance from torque held at the supporting leg joints.
PROBES = [(0, 0), (1, 0), (3, 0), (6, 0), (12, 0), (0, 1), (0, 3), (0, 6), (6, 1)]


def replay(action, legs_nm, wheels_nm):
    if not (legs_nm or wheels_nm):
        return action.factory
    urdf = Path(action.source["urdf"])
    xml = dynamics.model_xml(ET.parse(urdf).getroot(), urdf.with_suffix(".xml"), urdf.with_name("scene.xml"))
    root = ET.fromstring(xml)
    for name in dynamics.JOINTS:
        joint = root.find(f".//worldbody//joint[@name='{name}']")
        joint.set("frictionloss", str(wheels_nm if name.endswith("_foot_joint") else legs_nm))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    dynamics.check_physics(model, dynamics.load_urdf(urdf))
    for name in dynamics.JOINTS:
        dof = int(model.jnt_dofadr[model.joint(name).id])
        assert model.dof_frictionloss[dof] == (wheels_nm if name.endswith("_foot_joint") else legs_nm)
    return dynamics.simulate(replace(action.robot, model=model), *action.inputs)


def evaluate(directory, probes, curves_path=None):
    action = Action(directory)
    assert not np.any(action.robot.model.dof_frictionloss)
    with np.load(directory / "native.npz", allow_pickle=False) as packets:
        board = packets["raw_imu_send_ns"]
        rest = (board >= action.inputs[0]) & (board <= action.ref)
        t = (board[rest] - action.ref) / 1e9
        _, real_tilt, _ = euler(packets["raw_imu"][rest, 6:10])
    results = []
    curves = {"pre_t": t, "real_tilt": real_tilt, "post_t": action.t, "real_yaw": action.yaw}
    for legs, wheels in probes:
        sim = replay(action, legs, wheels)
        _, tilt, _ = euler(sim["quat_xyzw"])
        before = np.interp(t, (sim["t_ns"] - action.ref) / 1e9, tilt)
        metrics, motion = action.evaluate(sim)
        if curves_path is not None:
            label = "factory" if (legs, wheels) == (0, 0) else "candidate"
            curves[label + "_tilt"] = before
            curves[label + "_yaw"] = motion["yaw_deg"]
        results.append(dict(leg_frictionloss_nm=legs, wheel_frictionloss_nm=wheels,
                            static_imu_samples=len(t), static_duration_s=float(-t[0]),
                            static_tilt_rmse_deg=float(np.sqrt(np.mean((before-real_tilt)**2))),
                            reference_tilt_sim_deg=float(before[-1]), reference_tilt_real_deg=float(real_tilt[-1]),
                            turn_metrics=metrics))
    if curves_path is not None:
        np.savez_compressed(curves_path, **curves)
    return dict(run_uuid=action.source["run_uuid"], native_sha256=digest(directory/"native.npz"),
                urdf_sha256=action.source["urdf_sha256"], probes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    first = evaluate(args.inputs / "001", PROBES)
    best = min(first["probes"], key=lambda row: row["static_tilt_rmse_deg"])
    pair = (best["leg_frictionloss_nm"], best["wheel_frictionloss_nm"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    validation = evaluate(args.inputs / "002", list(dict.fromkeys([(0, 0), pair])),
                          curves_path=args.output.with_suffix(".npz"))
    assert first["run_uuid"] != validation["run_uuid"]
    doc = dict(selection="Minimum standing tilt RMSE on 001 prior to the turn. All models retain the recorded MIT stream; "
                         "frozen winner tested on the same-session 002 episode. Dry friction is a sensitivity parameter, not measured.",
               mujoco_version=mujoco.__version__, code_sha256=digest(Path(__file__)),
               locked_leg_wheel_nm=list(pair), training=first, holdout=validation)
    args.output.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
