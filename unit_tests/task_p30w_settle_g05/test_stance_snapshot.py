import unittest
import numpy as np
from stance_snapshot import radius
from contact_project import projection, passes
from core_v01.controller import Q_STAND


class WheelProjection(unittest.TestCase):
    def test_reachable_symmetric(self):
        h = radius(Q_STAND, np.array([0.0, 0.0, -1.0]))
        self.assertLess(np.ptp(h), 1.0e-8)
        np.testing.assert_array_equal(projection(h, h, "max"), 0.0)

    def test_incoming_only(self):
        h = np.array([0.41, 0.39, 0.40, 0.40])
        p = np.array([0.4, 0.42, 0.40, 0.38])
        np.testing.assert_allclose(projection(h, p, "max"), [0.0, 0.02, 0.0, 0.0])
        self.assertGreater(projection(h, p, "mean")[1], 0.02)
        with self.assertRaises(ValueError):
            projection(h, p, "min")
        with self.assertRaises(ValueError):
            projection(h, p[:2], "max")

    def test_gates(self):
        self.assertFalse(passes({"status": "limit_or_stop"}, {}))
