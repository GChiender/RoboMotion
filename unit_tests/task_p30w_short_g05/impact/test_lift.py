"""Focused regression for the causal, zero-velocity landing interval."""

import unittest
import numpy as np
from core_v01.controller import Q_STAND, targets

if __package__:
    from .lift import Lift, correct_lift
    from .probe import run
else:
    from lift import Lift, correct_lift
    from probe import run


class TestArc(unittest.TestCase):
    def test_inactive_unchanged(self):
        c = Lift("hold_linear_tau_takeoff")
        u = targets(Q_STAND, 0.0)
        old = u.copy()
        correct_lift(c, u, np.zeros(3), Q_STAND, "takeoff")
        np.testing.assert_array_equal(u, old)

    def test_only_swing_pitch_reference_can_change(self):
        c = Lift("hold_linear_tau_takeoff")
        c.origin = -1
        c.restarting = c.high_rate = True
        c.age = 0.4
        c.velocity[2] = -1.2
        c.blend = c.turn_share = c.spin_mix = 1.0
        c.phase = 0.48  # swing FR and RL, just before contact
        u = targets(Q_STAND, 0.0)
        old = u.copy()
        correct_lift(c, u, np.zeros(3), Q_STAND, "takeoff")
        np.testing.assert_array_equal(u[:, 1:], old[:, 1:])
        d = u[:, 0] - old[:, 0]
        np.testing.assert_array_equal(np.flatnonzero(d), [5, 6, 9, 10])
        np.testing.assert_allclose(d[8:12], -2.0 * d[4:8], atol=1e-14)
        self.assertGreater(d[10], 0.0)

    def test_direct_and_smoothed_commands(self):
        for shape, variant in [
            ("step", "hold_linear_tau_takeoff"),
            ("smooth", "hold_none"),
        ]:
            old = run(("none", shape))
            v = run((variant, shape))
            self.assertEqual((v["status"], v["clips"], v["touch"]), ("complete", 0, 0))
            self.assertGreater(v["margin"], 0)
            self.assertLess(v["peak_N"], old["peak_N"])
            self.assertLess(v["whole_RL_N"], old["whole_RL_N"])
            self.assertLess(abs(v["error"]), abs(old["error"]))
            if shape == "step":
                self.assertGreater(v["window_N"], old["window_N"])
