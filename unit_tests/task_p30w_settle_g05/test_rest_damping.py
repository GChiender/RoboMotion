import unittest
import numpy as np
from rest_damping import hip_damping, agree, FORE


class Decay(unittest.TestCase):
    def test_only_same_sense_or_zero(self):
        self.assertEqual(agree(-0.1, 0.2), 0)
        self.assertEqual(agree(-0.2, 0.0), 0.0)
        self.assertAlmostEqual(agree(-0.2, -0.3), -0.25)

    def test_pure_yaw_opposition(self):
        for w in [-0.2, 0, 0.3]:
            x = hip_damping(w, 0.02)
            self.assertAlmostEqual(float(x.sum()), 0.0)
            self.assertAlmostEqual(float(x @ FORE / 4) * (0.447 / 0.3015) / 0.02, w)
