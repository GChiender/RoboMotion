"""Fine-grid identification from native feedback with a known analytic step response."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

MOTION = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MOTION), str(MOTION / "tests")]
from test_calibration_fit import observation
import calibration_fit as native
from calibration_refined import fit_parameters


def response(lag_scale=1.0, coupled=False):
    """Model an unobservable hip drag or, on request, indistinguishable lag and drag."""
    def simulate(robot, t0, t1, initial, times, commands, parameters):
        row, axis = np.argwhere(np.diff(commands[:, :, 2], axis=0) != 0)[0]
        onset, force = times[row + 1], commands[row + 1, axis, 2]
        stamps = np.arange(t0, t1 + native.MS, native.MS, dtype=np.int64)
        name = native.JOINTS[axis]
        lag = parameters[name]["delay_ms"] * lag_scale
        drag = 0 if name.endswith("_hip_joint") else parameters[name]["extra_damping_nm_s_rad"]
        if coupled:
            lag += drag * 16
            drag = 0
        age = np.maximum((stamps - onset) * 1e-9 - lag / 1000, 0)
        q = np.zeros((len(stamps), len(native.JOINTS)))
        dq = np.zeros_like(q)
        q[:, axis] = force * 15 * age**2 * np.exp(-drag * 30 * age)
        dq[:, axis] = force * 30 * age * np.exp(-drag * 30 * age) * (1 - drag * 15 * age)
        return dict(t_ns=stamps, q=q, dq=dq)

    return simulate


def release(simulate, axis, sequence, lag, drag, force):
    window, event = observation(sequence, force)
    if axis != 3:
        window["raw_target"][:, axis, 2] = window["raw_target"][:, 3, 2]
        window["raw_target"][:, 3, 2] = 0
    name = native.JOINTS[axis]
    event["changes"][0]["joint"] = name
    parameters = native.factory_parameters()
    parameters[name].update(delay_ms=lag, extra_damping_nm_s_rad=drag)
    prepared = native.prepare_window(window)
    sim = simulate(None, *prepared[:5], parameters=parameters)
    for field in ("q", "dq"):
        window[field][:, axis] = np.interp(
            window["send_ns"] - prepared[0], sim["t_ns"] - prepared[0], sim[field][:, axis]
        )
    return f"training/{sequence}", event, native.prepare_window(window)


class RefinedFit(unittest.TestCase):
    def test_off_grid_delay_and_midpoint_viscosity(self):
        sim = response()
        training = [
            release(sim, axis, i + 2 * axis, 17, 0.375, force)
            for axis in (0, 3) for i, force in enumerate((2.0, -1.7))
        ]
        with patch.object(native, "simulate", sim):
            params, diag = fit_parameters(None, iter(training))
        self.assertEqual(params["FL_foot_joint"], dict(delay_ms=17.0, extra_damping_nm_s_rad=0.375))
        self.assertEqual(params["FL_hip_joint"], dict(delay_ms=17.0, extra_damping_nm_s_rad=0.0))
        self.assertEqual(diag["delay_grid_ms"], list(range(41)))
        self.assertEqual(diag["parameter_fingerprint"], native.parameter_fingerprint(params))
        hip, foot = (diag["by_joint"][f"FL_{axis}_joint"] for axis in ("hip", "foot"))
        self.assertEqual(hip["status"], "fitted")
        self.assertEqual(foot["status"], "fitted")
        self.assertEqual(len(hip["sensitivity_rms"]), 1)
        self.assertIsNone(hip["sensitivity_cosine"])
        self.assertEqual(len(foot["sensitivity_rms"]), 2)
        self.assertLess(foot["sensitivity_cosine"], 0.985)

    def test_hip_search_includes_both_delay_endpoints(self):
        sim = response()
        for lag, status in [(0, "factory_best"), (40, "fitted")]:
            training = [release(sim, 0, i, lag, 0.0, force) for i, force in enumerate((2.0, -1.7))]
            with self.subTest(lag=lag), patch.object(native, "simulate", sim):
                params, diag = fit_parameters(None, iter(training))
                self.assertEqual(diag["by_joint"]["FL_hip_joint"]["status"], status)
                self.assertEqual(params["FL_hip_joint"], dict(delay_ms=float(lag), extra_damping_nm_s_rad=0.0))

    def test_weak_or_conflicting_hip_releases_keep_factory(self):
        for scale, targets, status in [(0.0001, (17, 17), "unidentifiable"), (1, (0, 32), "no_improvement")]:
            sim = response(scale)
            training = [release(sim, 0, i, lag, 0, 2.0) for i, lag in enumerate(targets)]
            with self.subTest(status=status), patch.object(native, "simulate", sim):
                params, detail = fit_parameters(None, iter(training))
                hip = detail["by_joint"]["FL_hip_joint"]
                self.assertEqual(hip["informative_release_count"], 2)
                self.assertEqual(hip["status"], status)
                self.assertEqual(params, native.factory_parameters())

    def test_indistinguishable_non_hip_delay_and_viscosity_keep_factory(self):
        sim = response(coupled=True)
        training = [release(sim, 3, i, 16, 0, force) for i, force in enumerate((2.0, -1.7))]
        with patch.object(native, "simulate", sim):
            params, detail = fit_parameters(None, iter(training))
        foot = detail["by_joint"]["FL_foot_joint"]
        self.assertEqual(foot["status"], "unidentifiable")
        self.assertGreater(foot["sensitivity_cosine"], 0.985)
        self.assertEqual(params, native.factory_parameters())

    def test_metadata_and_duplicate_window_supply_no_additional_evidence(self):
        sim = response()
        trial = release(sim, 0, 0, 17, 0, 2.0)
        trial[1].update(truth={"delay_ms": 39}, holdout="/forbidden/holdout")
        with patch.object(native, "simulate", sim), patch("builtins.open", side_effect=AssertionError), \
             patch.object(Path, "open", side_effect=AssertionError):
            params, detail = fit_parameters(None, iter([trial, trial]))
        diag = detail["by_joint"]["FL_hip_joint"]
        self.assertEqual([r["window"] for r in diag["used_releases"]], ["training/0"])
        self.assertEqual(diag["status"], "insufficient_excitation")
        self.assertEqual(params, native.factory_parameters())
