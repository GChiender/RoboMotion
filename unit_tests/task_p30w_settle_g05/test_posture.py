"""Maintain previous right landings while the new caught turns stabilize."""

import unittest
import numpy as np
from measure import straight
from bounds_trace import intervention
from wheel_margin import Reserved
from sensed_return import Sensed
from posture import SupportTurn, entry_rule
from pressure import LIVE


class PostureTests(unittest.TestCase):
    def test_decreasing_lean_and_stationary_end(self):
        w = np.array([0.18, -0.15, -0.55])
        g = np.array([-0.008, -0.01, -0.999918])
        self.assertEqual(entry_rule(w, g, -LIVE), "running")
        self.assertEqual(entry_rule(w, g, -0.6), "roll")
        self.assertEqual(entry_rule(-w, g, -0.6), "existing")
        self.assertEqual(entry_rule(w, g, -1.0e-14), "pitch")
        self.assertEqual(entry_rule(0 * w, g, 0.0), "existing")
        for bad in [np.nan, -np.inf, 0.7]:
            with self.assertRaises(ValueError):
                entry_rule(w, g, bad)

    def test_constrained_integrator_cannot_arrest_a_fall(self):
        with self.assertRaisesRegex(ValueError, "proportional turn exceeds"):
            straight(intervention()[0], Reserved)

    def test_original_early_peak_untouched(self):
        earlier = straight(cls=Sensed)
        after = straight(cls=SupportTurn)
        self.assertEqual(earlier["rl_early"], after["rl_early"])

    def test_physical_recovery(self):
        for k in [
            *intervention(),
            ("step", 0.9, -1.3, 184, 13, 1, 150),
            ("step", 0.9, -1.3, 185, 7, 1, 150),
        ]:
            with self.subTest(k=k):
                a = straight(k, SupportTurn)
                self.assertEqual(
                    (a["quiet500"], a["clips"], a["wheel"], a["pre"], a["ref_change"]),
                    (1, 0, 0, 0, 0),
                )
