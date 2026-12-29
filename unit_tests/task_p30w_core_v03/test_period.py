import unittest
import numpy as np


class Memory(unittest.TestCase):
    def test_filter_separates_alternating_from_primary(self):
        from period_filter import Memory

        m = Memory()
        u = np.arange(200) / 50.0
        target = 1.0 + np.cos(2 * np.pi * u)
        z = target + 0.7 * np.sin(np.pi * u)
        y = np.array([m.value(x, 1.0, 1) for x in z])
        np.testing.assert_allclose(y[100:], target[100:], atol=1.0e-10)
        np.testing.assert_array_equal(y[:50], z[:50])

    def test_fractional_period_and_direction(self):
        from period_filter import Memory

        m = Memory()
        for j in range(140):
            y = m.value(float(j), 1.0 / (0.02 * 47.5), 1)
        self.assertAlmostEqual(y, 139.0 - 0.5 * 47.5, places=10)
        self.assertEqual(m.value(19.0, 0.8, -1), 19.0)
        self.assertLessEqual(len(m.data), 2)

    def test_missing_and_invalid_clock(self):
        from period_filter import Memory

        m = Memory()
        for h in [float("nan"), -1.0, 0.0]:
            with self.assertRaises(ValueError):
                m.value(1.0, h, 1)
