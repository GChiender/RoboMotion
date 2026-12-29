import unittest
import numpy as np
from core_v01.controller import Q_STAND
from contact_readout import predicted, telemetry, summarize
from preflight import frozen
from measure import ROOT, rows


class ContactReadout(unittest.TestCase):
    def test_no_truth_inputs(self):
        q = Q_STAND.copy()
        g = np.array([0.0, 0.0, -1.0])
        mask, v = predicted(np.zeros(3), g, q, np.zeros(16))
        self.assertTrue(any(mask))
        np.testing.assert_array_equal(v, [0.0, 0.0])
        np.testing.assert_array_equal(q, Q_STAND)
        with self.assertRaises(ValueError):
            predicted(np.zeros(3), g, q, np.zeros(15))
        with self.assertRaises(ValueError):
            predicted(np.zeros(3), np.zeros(3), q, np.zeros(16))

    def test_three_surfaces_and_history(self):
        baseline = rows(ROOT / "verified/preflight/mid.csv")
        jobs = frozen()
        for j in [0, 4, 599]:
            info, d = telemetry((jobs[j], baseline[j]))
            self.assertEqual(d.shape, (111, 14))
            self.assertEqual(info["sha"], baseline[j]["trace_sha"])
            stat = summarize(d[18:36])
            self.assertEqual(stat["ticks"], 18)
            self.assertLessEqual(stat["no_support"], stat["ticks"])


class LagCheck(unittest.TestCase):
    def test_alignment_only_changes_posture_at_fixed_age(self):
        from observe_lag import align

        gyro = np.array([0.0, 1.0, 0.0])
        down = np.array([0.0, 0.0, -1.0])
        q = Q_STAND.copy()
        dq = np.linspace(-0.1, 0.1, 16)
        _, g, a, _ = align(gyro, down, q, dq, "joint_time")
        np.testing.assert_allclose(
            g, [np.sin(0.003), 0.0, -np.cos(0.003)], atol=1.0e-15
        )
        np.testing.assert_array_equal(a, q)
        _, g, a, _ = align(gyro, down, q, dq, "current")
        np.testing.assert_allclose(
            g, [np.sin(0.005), 0.0, -np.cos(0.005)], atol=1.0e-15
        )
        np.testing.assert_array_equal(a, q + 0.002 * dq)
        with self.assertRaises(ValueError):
            align(gyro, down, q, dq, "future")
        np.testing.assert_array_equal(down, [0.0, 0.0, -1.0])
        np.testing.assert_array_equal(q, Q_STAND)
