"""Known torque-release clocks, factory identity and training-only plant identification."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

if importlib.util.find_spec("mujoco") is None:
    raise unittest.SkipTest("Requires the p30-sim2sim Python")

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import dynamics  # noqa: E402
from test_command_dynamics import NAMES, model_fixture, window  # noqa: E402

try:
    import calibration_fit as fit
except ModuleNotFoundError as error:
    if error.name != "calibration_fit":
        raise
    fit = None


MS = 1_000_000


def observation(sequence=0, force=2.0):
    w = window()
    base = int(w["t0_ns"]) + sequence * 500 * MS
    st = base + np.arange(100, dtype=np.int64) * 2 * MS
    tc = st - 130_000
    tu = base + np.arange(41, dtype=np.int64) * 5 * MS - 300_000
    for key, stamps in [("", st), ("raw_target_", tc), ("raw_imu_", tu)]:
        w[key + "send_ns"] = stamps
        w[key + "mono_ns"] = stamps - base + 10 * MS
    cmd = np.zeros((len(tc), 16, 7))
    cmd[:, :, 5] = 20
    cmd[55:, 3, 2] = force
    w["raw_target"] = cmd
    imu = np.zeros((len(tu), 10))
    imu[:, 9] = 1
    w["raw_imu"] = imu
    for k in ("q", "dq", "tau"):
        w[k] = np.zeros((len(st), 16))
    w.update(t0_ns=st[0], t1_ns=st[-1])
    event = dict(id=str(sequence), changes=[dict(joint=NAMES[3], field="effort", send_ns=int(tc[55]))])
    return w, event


class CalibratedPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.robot = dynamics.load_model(model_fixture(Path(cls.tmp.name)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.assertIsNotNone(fit, "training-only simulator calibration is missing")

    def test_exact_individual_release_times_passive_drag_and_factory_identity(self):
        w, event = observation()
        w["raw_target"][55:, 7, 2] = -2.0
        p = fit.prepare_window(w)
        model = self.robot.model
        step = model.opt.timestep
        damping = model.dof_damping.copy()
        vanilla = dynamics.simulate(self.robot, *p[:5])
        parameters = fit.factory_parameters()
        parameters[NAMES[3]].update(delay_ms=4.5, extra_damping_nm_s_rad=0.25)
        parameters[NAMES[7]].update(delay_ms=12)
        sim = fit.predict(self.robot, p, parameters)
        edge = event["changes"][0]["send_ns"]
        for j, lag, force in [(3, 4_500_000, 2), (7, 12_000_000, -2)]:
            k = sim["t_ns"].tolist().index(edge + lag)
            self.assertEqual(tuple(sim["tau"][k - 1 : k + 1, j]), (0, force))
        parameters[NAMES[3]]["extra_damping_nm_s_rad"] = 0.0
        undamped = fit.predict(self.robot, p, parameters)
        self.assertLess(abs(sim["dq"][-1, 3]), abs(undamped["dq"][-1, 3]))
        self.assertEqual(model.opt.timestep, step)
        np.testing.assert_array_equal(model.dof_damping, damping)
        for key, value in fit.predict(self.robot, p, fit.factory_parameters()).items():
            np.testing.assert_array_equal(value, vanilla[key])

    def test_delayed_history_is_real_and_contiguous(self):
        w, _ = observation()
        w["raw_target"][5:16, 3, 2] = 3.0
        p = fit.prepare_window(w)
        profile = fit.factory_parameters()
        profile[NAMES[3]]["delay_ms"] = 20.0
        self.assertEqual(fit.predict(self.robot, p, profile)["tau"][0, 3], 3.0)
        with self.assertRaises(dynamics.IneligibleWindow):
            dynamics.simulate(self.robot, *p[:3], p[3][p[3] >= p[0]], p[4][p[3] >= p[0]], parameters=profile)
        w["target_epoch"] = (np.arange(len(w["raw_target"])) >= 10).astype(int)
        with self.assertRaises(dynamics.IneligibleWindow):
            fit.prepare_window(w)

    def trial(self, i, force, truth):
        w, event = observation(i, force)
        p = fit.prepare_window(w)
        sim = fit.predict(self.robot, p, truth)
        for field in ("q", "dq"):
            for j in range(16):
                w[field][:, j] = np.interp(w["send_ns"] - p[0], sim["t_ns"] - p[0], sim[field][:, j])
        return str(i), event, fit.prepare_window(w)

    def test_known_delay_and_drag_recovered_and_unexcited_joints_retained(self):
        truth = fit.factory_parameters()
        truth[NAMES[3]].update(delay_ms=12.0, extra_damping_nm_s_rad=0.25)
        train = [self.trial(i, force, truth) for i, force in enumerate([2.0, -1.5])]
        profile, diagnostics = fit.fit_parameters(self.robot, train)
        self.assertEqual(profile, truth)
        self.assertEqual(diagnostics["by_joint"][NAMES[3]]["status"], "fitted")
        self.assertEqual(diagnostics["by_joint"][NAMES[0]]["status"], "insufficient_excitation")
        duplicate, details = fit.fit_parameters(self.robot, [train[0], train[0]])
        self.assertEqual(duplicate, fit.factory_parameters())
        self.assertEqual(details["by_joint"][NAMES[3]]["status"], "insufficient_excitation")

    def test_factory_ground_truth_does_not_create_a_correction(self):
        train = [self.trial(i, force, None) for i, force in enumerate([2.0, -1.5])]
        params, detail = fit.fit_parameters(self.robot, train)
        self.assertEqual(params, fit.factory_parameters())
        self.assertEqual(detail["by_joint"][NAMES[3]]["status"], "factory_best")

    def test_weak_sensitivity_and_contradictory_releases_keep_factory(self):
        for forces, delays, expected in [
            ([0.01, -0.015], [12, 12], "unidentifiable"),
            ([2.0, -2.0], [0, 32], "no_improvement"),
        ]:
            with self.subTest(status=expected):
                train = []
                for i, (force, delay) in enumerate(zip(forces, delays)):
                    truth = fit.factory_parameters()
                    truth[NAMES[3]]["delay_ms"] = delay
                    train.append(self.trial(i, force, truth))
                params, detail = fit.fit_parameters(self.robot, train)
                self.assertEqual(params, fit.factory_parameters())
                self.assertEqual(detail["by_joint"][NAMES[3]]["status"], expected)

    def test_profile_bounds_and_physics_identity(self):
        p = fit.factory_parameters()
        identity = fit.parameter_fingerprint(p)
        integer_zero = {name: {key: 0 for key in axis} for name, axis in p.items()}
        self.assertEqual(fit.parameter_fingerprint(integer_zero), identity)
        p[NAMES[3]]["delay_ms"] = 0.5
        self.assertNotEqual(fit.parameter_fingerprint(p), identity)
        for field, value in [
            ("delay_ms", -1),
            ("delay_ms", 41),
            ("extra_damping_nm_s_rad", 1.1),
            ("extra_damping_nm_s_rad", float("nan")),
        ]:
            with self.subTest(field=field, value=value):
                q = fit.factory_parameters()
                q[NAMES[3]][field] = value
                with self.assertRaises(ValueError):
                    fit.parameter_fingerprint(q)
        with tempfile.TemporaryDirectory() as folder:
            relocated = dynamics.load_model(model_fixture(Path(folder)))
        self.assertEqual(dynamics.model_fingerprint(self.robot), dynamics.model_fingerprint(relocated))
        relocated.limits[3] -= 0.5
        self.assertNotEqual(dynamics.model_fingerprint(self.robot), dynamics.model_fingerprint(relocated))

    def test_overlapping_native_feedback_cannot_supply_two_independent_training_trials(self):
        w, first = observation()
        target = w["raw_target"]
        target[60:, 3, 2] = 0
        target[85:, 3, 2] = 2
        # Sustained measurable excursions separated by a quiet baseline; both event clips overlap.
        w["dq"][56:60, 3] = 0.1
        w["dq"][86:, 3] = 0.1
        second = dict(
            id="other",
            changes=[dict(joint=NAMES[3], field="effort", send_ns=int(w["raw_target_send_ns"][85]))],
        )
        prepared = fit.prepare_window(w)
        params, detail = fit.fit_parameters(self.robot, [("s/1", first, prepared), ("s/2", second, prepared)])
        self.assertEqual(len(detail["by_joint"][NAMES[3]]["used_releases"]), 1)
        self.assertEqual(params, fit.factory_parameters())
