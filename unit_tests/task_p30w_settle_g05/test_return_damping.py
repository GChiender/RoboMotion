import unittest
import numpy as np
from return_damping import (
    shrink,
    accumulator,
    screen_keys,
    fresh_keys,
    eligible,
    trial,
    choice,
    names,
)
from angle_control import Approach
from delay_check import CONDITIONS


class Passive(unittest.TestCase):
    def test_shrink(self):
        for sign in (1, -1):
            x = 0.04 * sign
            self.assertEqual(shrink(x, 0.1 * sign, 1), x)
            self.assertEqual(shrink(x, -np.deg2rad(0.5) * sign, 1), x)
            self.assertEqual(shrink(x, -0.1 * sign, 1), 0.0)
            y = shrink(x, -(np.deg2rad(1.0) + Approach.horizon * 0.02) * sign, 1)
            self.assertAlmostEqual(y, 0.02 * sign)
            for k in range(-160, 161):
                v = shrink(x, np.deg2rad(0.02 * k), 0.5)
                self.assertTrue(0 <= v * sign <= abs(x))
        for combo in [(1, np.inf, 1), (np.nan, 0, 0.5), (1, 0, 2)]:
            with self.assertRaises(ValueError):
                shrink(*combo)

    def test_reset(self):
        q = accumulator(None, 0.0, 0.2, True)
        self.assertEqual(q, (0.2, 0.0))
        q = accumulator(*q, 0.1, True)
        self.assertAlmostEqual(q[1], 0.003)
        self.assertEqual(accumulator(*q, 0.3, False), (None, 0.0))

    def test_dev_before_success(self):
        a = screen_keys()
        self.assertGreaterEqual(len(a), 156)
        self.assertEqual(len(fresh_keys()), 5120)
        self.assertEqual(set(k[0] for k in a), set(CONDITIONS))
        self.assertEqual(set(names), {"return05", "return10"})
        x = dict(fails=0, max=1.95, mae=0.8, pass1=31)
        y = dict(x, max=1.93, mae=0.78)
        self.assertFalse(eligible(x, x))
        self.assertTrue(eligible(x, y))
        self.assertFalse(eligible(x, {**y, "pass1": 30}))
        self.assertFalse(eligible(x, {**y, "fails": 1}))
        self.assertIsNone(choice(x, {k: x for k in names}))
        self.assertEqual(choice(x, {k: y for k in names}), "return10")

    def test_one_development_replay(self):
        k = ("thigh_late", (-1, 0.9, -1.3, 181, 45, 15))
        r = trial(("return10", k))
        self.assertTrue(r["unchanged_prefix"])
        self.assertGreaterEqual(r["less"], 0)

    def test_restart_clock_unchanged(self):
        try:
            r = trial(("return05", ("all_4ms", (-1, 0.5, 1.3, 163, 20, 31))))
        except ValueError as err:
            self.fail(str(err))
        self.assertEqual(r["unchanged_prefix"], 1)
        self.assertEqual(r["active_s"], 1.52)
