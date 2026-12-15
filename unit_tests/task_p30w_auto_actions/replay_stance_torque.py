"""Test static force-balance witnesses as independent model torque biases."""
import argparse
import json
from pathlib import Path

import numpy as np

from replay_right_ground import Action, digest, dynamics, euler


def run(inputs, static_report):
    support = json.loads(static_report.read_text())
    assert support["joint_names"] == dynamics.JOINTS
    sample = support["trials"]["001"][4]
    assert -1.51 < sample["offset_from_reference_s"] < -1.49
    solutions = sample["effort"]
    # The rim with exact feedback wheel torque has no feasible solution on
    # this sample. Keep that distinction when comparing illustrative witnesses.
    cases = {"factory": np.zeros(16)}
    for key, footprint in (("mit", "rim"), ("mit_legs_reported_wheels", "wide")):
        result = solutions[key][footprint]
        assert result["status"] == "optimal"
        bias = np.array(result["signed_leg_correction_nm_in_model_order"])
        assert np.all(bias[3::4] == 0)
        cases[key + "_" + footprint] = bias
    rows = {}
    for trial in ("001", "002"):
        action = Action(inputs/trial)
        assert action.source["run_uuid"] == support["uuid"][trial]
        t0, t1, state, times, commands = action.inputs
        with np.load(inputs/trial/"native.npz", allow_pickle=False) as native:
            t = native["raw_imu_send_ns"]
            rest = (t >= t0) & (t <= action.ref)
            tx = (t[rest] - action.ref) * 1e-9
            _, real_tilt, _ = euler(native["raw_imu"][rest, 6:10])
        rows[trial] = {}
        for key, bias in cases.items():
            if key == "factory":
                sim = action.factory
            else:
                # Adding a constant before the existing torque limiter is
                # equivalent to a model actuator bias, leaving original packets intact.
                effective = commands.copy()
                effective[:, :, 2] += bias
                sim = dynamics.simulate(action.robot, t0, t1, state, times, effective)
            metrics, _ = action.evaluate(sim)
            _, sim_tilt, _ = euler(sim["quat_xyzw"])
            at = np.interp(tx, (sim["t_ns"]-action.ref)*1e-9, sim_tilt)
            rows[trial][key] = dict(static_tilt_rmse_deg=float(np.sqrt(np.mean((at-real_tilt)**2))),
                                     reference_sim_tilt_deg=float(at[-1]), turn_metrics=metrics)
    return dict(static_source=static_report.name, training_uuid=support["uuid"]["001"],
                offsets_in_model_joint_order_nm={k:v.tolist() for k,v in cases.items()},
                samples="Fixed 001 midpoint static sample at approximately -1.50 s. "
                        "No use of 002 to choose offsets. Rigid-body contact distributions and residual "
                        "torques are non-unique; these are sensitivity cases, not hardware commands.",
                joint_names=support["joint_names"], source_sha256=digest(static_report),
                code_sha256=digest(Path(__file__)), trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("support", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.inputs, args.support)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
