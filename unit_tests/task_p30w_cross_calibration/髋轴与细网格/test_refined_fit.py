"""Research search and release guards, on isolated observations with known timing."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
SDK = HERE.parents[2] / "Tools" / "p30w_motion"
sys.path[:0] = [str(HERE), str(SDK), str(SDK / "tests")]
import calibration_fit as original
from test_calibration_fit import observation

try:
    from refined_fit import fit_variant
except ModuleNotFoundError as error:
    if error.name != "refined_fit":
        raise
    # Exercise the unchanged estimator to record the behavioral difference in RED.
    def fit_variant(robot, training, mode):
        return original.fit_parameters(robot, training)


def response(lag_scale=1.0):
    """Analytic step response. The hip's drag direction is deliberately unobservable."""
    def simulate(robot, t0, t1, initial, times, commands, parameters):
        row, axis = np.argwhere(np.diff(commands[:, :, 2], axis=0) != 0)[0]
        onset, force = times[row + 1], commands[row + 1, axis, 2]
        stamps = np.arange(t0, t1 + original.MS, original.MS, dtype=np.int64)
        name = original.JOINTS[axis]
        lag = parameters[name]["delay_ms"] * lag_scale
        age = np.maximum((stamps - onset) * 1e-9 - lag / 1000, 0)
        drag = parameters[name]["extra_damping_nm_s_rad"] if not name.endswith("_hip_joint") else 0
        q = np.zeros((len(stamps), len(original.JOINTS)))
        dq = np.zeros_like(q)
        q[:, axis] = force * 15 * age**2 * np.exp(-drag * 30 * age)
        dq[:, axis] = force * 30 * age * np.exp(-drag * 30 * age) * (1 - drag * 15 * age)
        return dict(t_ns=stamps, q=q, dq=dq)
    return simulate


def release(simulate, axis, sequence, lag, drag, force):
    w, event = observation(sequence, force)
    if axis != 3:
        w["raw_target"][:, axis, 2] = w["raw_target"][:, 3, 2]
        w["raw_target"][:, 3, 2] = 0
    name = original.JOINTS[axis]
    event["changes"][0]["joint"] = name
    params = original.factory_parameters()
    params[name].update(delay_ms=lag, extra_damping_nm_s_rad=drag)
    prepared = original.prepare_window(w)
    sim = simulate(None, *prepared[:5], parameters=params)
    for field in ("q", "dq"):
        w[field][:, axis] = np.interp(
            w["send_ns"] - prepared[0], sim["t_ns"] - prepared[0], sim[field][:, axis]
        )
    return f"training/{sequence}", event, original.prepare_window(w)


class RefinedFit(unittest.TestCase):
    def test_hip_only_removes_drag_guard_and_preserves_other_axis_fit(self):
        sim = response()
        training = [
            release(sim, axis, i + 2 * axis, 12, 0.25, force)
            for axis in (0, 3) for i, force in enumerate((2.0, -1.7))
        ]
        with patch.object(original, "simulate", sim):
            legacy, old = original.fit_parameters(None, iter(training))
            params, diag = fit_variant(None, iter(training), "hip_fixed")
        self.assertEqual(old["by_joint"]["FL_hip_joint"]["status"], "unidentifiable")
        self.assertEqual(params["FL_hip_joint"], dict(delay_ms=12.0, extra_damping_nm_s_rad=0.0))
        self.assertEqual(diag["by_joint"]["FL_hip_joint"]["status"], "fitted")
        self.assertEqual(len(diag["by_joint"]["FL_hip_joint"]["sensitivity_rms"]), 1)
        self.assertIsNone(diag["by_joint"]["FL_hip_joint"]["sensitivity_cosine"])
        for name in original.JOINTS:
            if not name.endswith("_hip_joint"):
                self.assertEqual(params[name], legacy[name])
                for key, value in old["by_joint"][name].items():
                    self.assertEqual(diag["by_joint"][name][key], value)

    def test_integer_grid_recovers_off_grid_delay_and_midpoint_drag(self):
        sim = response()
        training = [
            release(sim, axis, i + 2 * axis, 17, 0.375, force)
            for axis in (0, 3) for i, force in enumerate((2.0, -1.7))
        ]
        with patch.object(original, "simulate", sim):
            params, diag = fit_variant(None, iter(training), "fine")
        self.assertEqual(params["FL_foot_joint"], dict(delay_ms=17.0, extra_damping_nm_s_rad=0.375))
        self.assertEqual(params["FL_hip_joint"], dict(delay_ms=17.0, extra_damping_nm_s_rad=0.0))
        self.assertEqual(diag["delay_grid_ms"], list(range(41)))
        self.assertEqual(diag["by_joint"]["FL_foot_joint"]["status"], "fitted")

    def test_weak_delay_sensitivity_and_conflicting_releases_keep_factory(self):
        for scale, targets, status in [(0.0001, (17, 17), "unidentifiable"), (1, (0, 32), "no_improvement")]:
            sim = response(scale)
            training = [release(sim, 0, i, lag, 0, 2.0) for i, lag in enumerate(targets)]
            with self.subTest(status=status), patch.object(original, "simulate", sim):
                params, detail = fit_variant(None, iter(training), "fine")
                hip = detail["by_joint"]["FL_hip_joint"]
                self.assertEqual(hip["informative_release_count"], 2)
                self.assertEqual(hip["status"], status)
                self.assertEqual(params, original.factory_parameters())

    def test_metadata_cannot_supply_extra_training_evidence(self):
        sim = response()
        training = release(sim, 0, 0, 17, 0, 2.0)
        training[1]["truth"] = {"delay_ms": 39}
        training[1]["holdout"] = "/forbidden/holdout"
        with patch.object(original, "simulate", sim), patch("builtins.open", side_effect=AssertionError), \
             patch.object(Path, "open", side_effect=AssertionError):
            params, detail = fit_variant(None, iter([training, training]), "fine")
        diag = detail["by_joint"]["FL_hip_joint"]
        self.assertEqual([r["window"] for r in diag["used_releases"]], ["training/0"])
        self.assertEqual(diag["status"], "insufficient_excitation")
        self.assertEqual(params, original.factory_parameters())
        self.assertEqual(detail.get("parameter_fingerprint"), original.parameter_fingerprint(params))


if __name__ == "__main__":
    unittest.main()
