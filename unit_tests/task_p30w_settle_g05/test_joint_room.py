import unittest
import numpy as np
from joint_room import adjusted, trial, FIX, correction
from core_v03.controller import SIDE
from settle import ROOM
from approach_waypoint import trial as original
from approach_review import verify


class JointAllocation(unittest.TestCase):
    def test_both_signs_differential_preserved(self):
        for s in (-1, 1):
            a = s * np.array([8.0, -ROOM, 9.0, -0.6])
            e = s * SIDE * 0.02016
            x = a - s * 0.32854
            u = adjusted(a, x, e)
            np.testing.assert_allclose(u, a)
            np.testing.assert_allclose(np.diff(u + e), np.diff(x + e))
            self.assertLess(max(abs(u + e)), 15)
            self.assertIs(adjusted(a, x, e * 0.5), x)

    def test_fractional_common_budget_and_reject_nonuniform(self):
        a = np.array([14.0, 0.0, 0.0, 0.0])
        x = a + 0.8
        e = SIDE * 0.3
        y = adjusted(a, x, e)
        self.assertAlmostEqual((y + e)[0], ROOM)
        np.testing.assert_allclose(np.diff(y + e), np.diff(x + e))
        with self.assertRaises(ValueError):
            adjusted(a, x + np.array([0.0, 0.1, 0.0, 0.0]), e)
        with self.assertRaises(ValueError):
            adjusted(a, x, e * np.nan)
        self.assertIs(adjusted(a, x, e * 5), x)

    def test_integrator_requires_active_right_turn(self):
        np.testing.assert_equal(correction(-0.1, 0.0, 3.0, 0.5), np.zeros(4))
        np.testing.assert_equal(correction(0.8, 0.0, 3.0, 0.5), np.zeros(4))

    def test_physical_counterexample_and_control(self):
        key = ("wheel_late", (1, 0.9, -1.3, 163, 1, 31))
        u, v = original(("horizon", key))
        self.assertEqual((v["wheel"], v["final_peak"]), (1, 15))
        d, r = trial((FIX, key))
        self.assertGreater(r["projections_joint"], 0)
        self.assertEqual(r["initial_fix"], 353)
        self.assertEqual(r["wheel"], 0)
        np.testing.assert_array_equal(d["mit"][:353], u["mit"][:353])
        self.assertLess(max(abs(d["mit"][353, 12:, 1])), 15)
        verify(d, dict(r, version="horizon"))
        key = ("nominal", (-1, 0.7, 1.3, 150, 1, 31))
        d, r = trial((FIX, key))
        u, v = original(("horizon", key))
        self.assertEqual(r["projections_joint"], 0)
        for k in u:
            np.testing.assert_array_equal(u[k], d[k])
