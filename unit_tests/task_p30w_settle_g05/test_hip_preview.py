import unittest
import numpy as np
from hip_preview import change, advance, DT, FORE


class JointTiming(unittest.TestCase):
    def test_hip_moment(self):
        for k in (-1, 1):
            u = change(k * 0.1)
            self.assertAlmostEqual(k * 0.1, float(FORE @ u / 4 * 0.447 / (0.3015 * DT)))
            self.assertAlmostEqual(float(np.sum(u)), 0.0)
            self.assertLess(float(max(abs(u))), 0.00136)

    def test_starting_brake(self):
        p = np.array([-1.015, -1.015])
        c = np.array([-1.107, -1.107])
        self.assertEqual(advance(-1.0, p, c, 0), 0.0)
        self.assertLess(advance(-1.0, p, c, 1), 0.0)
        self.assertEqual(advance(1.0, p, c, 1), 0.0)
        self.assertEqual(advance(1.0, None, c, 1), 0.0)
        self.assertEqual(advance(-1.0, c, p, 1), 0.0)
