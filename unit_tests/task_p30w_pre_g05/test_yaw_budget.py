import unittest
import numpy as np
import yaw_terms as y


class Momentum(unittest.TestCase):
    def test_earlier_same_impulse_larger_angle(self):
        first = y.integral(np.array([2.0, 0.0]), np.ones(3), 0.5)
        later = y.integral(np.array([0.0, 2.0]), np.ones(3), 0.5)
        self.assertAlmostEqual(first, 0.75)
        self.assertAlmostEqual(later, 0.25)
