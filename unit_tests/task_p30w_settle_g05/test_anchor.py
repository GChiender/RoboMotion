import unittest
import numpy as np
from measure import straight
from sensed_return import Sensed
from anchor import Anchored, authorize_recovery


class Distinguish(unittest.TestCase):
    def test_small_lean_no_rebuild(self):
        w = np.array([0.01, 0.1, -0.55])
        g = np.array([0.0143, -0.0077, -0.99986])
        self.assertFalse(authorize_recovery(w, g, -0.6))
        self.assertFalse(
            authorize_recovery(
                np.array([0.05, 0.0, -0.7]), np.array([0.001, -0.002, -0.9999975]), -0.8
            )
        )
        self.assertTrue(
            authorize_recovery(
                np.array([0.14, 0.1, -1.1]), np.array([0.004, -0.012, -0.99992]), -0.8
            )
        )
        self.assertFalse(
            authorize_recovery(
                np.array([0.1, -0.18, -0.3]), np.array([-0.005, -0.019, -0.999807]), 0.0
            )
        )
        self.assertTrue(
            authorize_recovery(
                np.array([0.1, -0.18, -0.3]), np.array([-0.034, -0.019, -0.99924]), 0.0
            )
        )

    def test_false_positive_stimuli_preserve_existing(self):
        for n, g in [(180, 7), (205, 10), (159, 9), (153, 19)]:
            k = ("step", 0.9, -1.3, n, g, 1, 150)
            with self.subTest(k=k):
                self.assertEqual(straight(k, Sensed), straight(k, Anchored))
