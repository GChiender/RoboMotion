from core_v01.controller import Q_STAND
from restart_join import Join
from transition import Transition
import numpy as np
import unittest
from handover import Handover
from fixed_cases import schedule, cd, World, ZERO
from scan_join import finish


def init(label, mu, before):
    w = cd.physical(World(controller=Handover(label)), mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    for z in before:
        w.step((0.0, 0.0, z))
    return w


class Handoff(unittest.TestCase):
    def test_short_direct(self):
        before, after, stand = schedule("step", -1.3, 150, 8, 1, 150)
        w = init("new", 0.9, before)
        result = finish(w, after, stand)
        self.assertEqual(result["outcome"], "complete")
        self.assertEqual(result["stopped"], 1)
        self.assertLess(result["second_deg"], 0)

    def test_left_prefix_has_no_clipping(self):
        from check_grid import warm

        for gap, sign in ((12, 1), (24, -1)):
            with self.subTest(gap=gap):
                before, after, stand = schedule("step", 1.3, 150, gap, sign, 150)
                r = finish(warm(0.9, before), after, stand)
                self.assertEqual(
                    (r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0)
                )


def apply(c, z, g=-1.0, x=0.0):
    return c.step(
        np.zeros(3), np.array([0.0, 0.0, g]), Q_STAND, np.zeros(16), [x, 0.0, z]
    )


class CandidateTest(unittest.TestCase):
    def test_no_reset_of_request_velocity(self):
        new, old = Transition(), Join("forecast")
        for i, z in enumerate([-1.3] * 150 + [0.0] * 8 + [-1.3] * 30 + [0.0] * 50):
            a = apply(new, z)
            b = apply(old, z)
            if i < 158:
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(new.velocity, old.velocity)
            np.testing.assert_array_equal(a[:, 5], b[:, 5])
            self.assertEqual(new.command_ref, z)
            if i == 158:
                self.assertTrue(new.active and new.restarting)

    def test_float_zero(self):
        new = Transition()
        for z in [-1.3] * 150 + [0.0] * 13:
            apply(new, z)
        self.assertLess(abs(new.velocity[2]), 1e-8)
        apply(new, -1.3)
        self.assertTrue(new.active and new.restarting)

    def test_right_ramp_with_residual_motion(self):
        from check_grid import warm

        for gap in (4, 10, 16):
            before, after, stand = schedule("smooth", -1.3, 250, gap, 1, 250)
            r = finish(warm(0.9, before), after, stand)
            self.assertEqual(
                (r["stopped"], r["clips"], r["wheel_limit"], r["ref_change_deg"]),
                (1, 0, 0, 0),
            )

    def test_invalid_and_tilt(self):
        for z in (1.301, np.inf, np.nan):
            with self.assertRaises(ValueError):
                apply(Transition(), z)
        with self.assertRaises(ValueError):
            apply(Transition(), -1.3, g=-0.6)

    def test_mixed_and_reset(self):
        a = Transition()
        for z in [-1.3] * 40 + [0.0] * 8 + [-1.3] * 24:
            apply(a, z)
        self.assertTrue(a.active)
        apply(a, -0.18, x=0.1)
        self.assertFalse(a.active or a.left_hold)
        a.reset()
        self.assertEqual(
            (a.prior_peak, a.heading_error, a.active, a.gap), (0.0, 0.0, False, 0)
        )
        np.testing.assert_array_equal(apply(a, -1.3), apply(Join("forecast"), -1.3))

    def test_slow_unchanged(self):
        new, old = Transition(), Join("forecast")
        for z in [-0.18] * 35 + [0.0] * 20 + [-0.18] * 35:
            np.testing.assert_array_equal(apply(new, z), apply(old, z))
