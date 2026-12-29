import unittest
import numpy as np
from rebound import Oscillation, update, VARIANTS, Slow


class Bearing(unittest.TestCase):
    def test_only_nonzero_crossings(self):
        state = Oscillation()
        self.assertEqual(
            [state.push(x) for x in (0, 0, -2, -1, 0, 1, 0, 1, -1, -4, 0)],
            [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2],
        )

    def test_deactivation_and_symmetry(self):
        for sign in [-1, 1]:
            for tick in range(4):
                for mode in VARIANTS:
                    a, b = 3 * sign, 1 * sign
                    x = update(mode, a, b, tick)
                    self.assertEqual(x, -update(mode, -a, -b, tick))
                    self.assertGreaterEqual(x * b, 0)
                    self.assertLessEqual(abs(x), max(abs(a), abs(b)))
                    if mode == "bound":
                        self.assertLessEqual(abs(x), abs(b))
                    if mode == "first":
                        self.assertEqual(x, b if tick else 2 * sign)
                    if mode == "second":
                        self.assertEqual(x, b if tick >= 2 else 2 * sign)
                    if mode == "return":
                        self.assertEqual(x, 2 * sign if tick == 1 else b)

    def test_input_limits(self):
        self.assertEqual(update("second", None, 3, 0), 3)
        self.assertEqual(update("second", -1, 1, 1), 0)
        with self.assertRaises(ValueError):
            update("unavailable", 1, 1, 0)
        with self.assertRaises(ValueError):
            Oscillation().push(float("nan"))
