import unittest
import math
import numpy as np
from projection_law import distribution, as_cdf, slew_change


class Law(unittest.TestCase):
    def test_initial_limits(self):
        a = distribution(48)
        self.assertEqual(len(a), 18)
        expected = math.erfc(math.atanh(0.25) / 0.2 / 2**0.5)
        self.assertAlmostEqual(a[0]["slew"], expected, places=12)
        self.assertAlmostEqual(a[0]["reset_above"], 0.0, places=12)
        self.assertAlmostEqual(a[0]["reset_equal"], expected, places=12)
        self.assertAlmostEqual(a[0]["slew_any"], 1 - (1 - expected) ** 16, places=12)
        self.assertGreater(a[1]["reset_above"], 0)
        self.assertGreater(a[-1]["reset_above"], 0)
        self.assertLess(a[-1]["reset_above"], expected)

    def test_atoms(self):
        x = np.arange(-4, 5) * 0.25
        F = as_cdf(x, 0.2)
        np.testing.assert_allclose(F, 1 - F[::-1], atol=1.0e-15)
        self.assertEqual(F[0], 0.0)
        self.assertEqual(F[-1], 1.0)
        self.assertEqual(F[4], 0.5)
        ref = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(
            slew_change(ref, F), [0, 0, 0, F[3], 0.5, 1, 1, 1, 1]
        )
        with self.assertRaises(ValueError):
            as_cdf(np.array([0.25]), 0.0)
        with self.assertRaises(ValueError):
            as_cdf(np.array([float("nan")]), 0.2)

    def test_quadrature(self):
        a, b = distribution(32), distribution(64)
        for x, y in zip(a, b, strict=True):
            for k in x:
                self.assertAlmostEqual(x[k], y[k], places=10)
