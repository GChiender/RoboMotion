import unittest
import numpy as np


class Rhythm(unittest.TestCase):
    def test_oscillating_and_alternating(self):
        from rhythm import amplitude, repeat

        t = np.arange(600) * 0.02
        q = np.column_stack((np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)))
        a = np.column_stack((np.sin(np.pi * t), np.cos(np.pi * t)))
        x = amplitude(t, q + 0.3 * a, 1.0)
        self.assertAlmostEqual(x[0], 0.3)
        self.assertAlmostEqual(x[1], 1.0)
        self.assertLess(repeat(t, q, 1.0), 1.0e-10)
        self.assertGreater(repeat(t, a, 1.0), 1.0)
        self.assertLess(repeat(t, a, 2.0), 1.0e-10)

    def test_too_short(self):
        from rhythm import repeat

        with self.assertRaises(ValueError):
            repeat(np.arange(10) * 0.02, np.zeros((10, 12)), 2.0)
