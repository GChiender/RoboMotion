import unittest
import numpy as np
from govern import common, anticipate, budget, actual_hip_delay
from settle import ROOM


class Constraints(unittest.TestCase):
    def test_first_order_anticipation(self):
        prev = np.full(2, -1.107)
        now = np.full(2, -1.219)
        self.assertAlmostEqual(actual_hip_delay, 0.008)
        self.assertAlmostEqual(anticipate(-1, prev, now, 0.1), -0.1)
        self.assertAlmostEqual(anticipate(-1, prev, now, 0.2), -0.2)
        self.assertEqual(anticipate(-1, now, prev, 0.2), 0)
        self.assertEqual(anticipate(1, prev, now, 0.2), 0)
        self.assertEqual(anticipate(1, None, now, 0.2), 0)

    def test_collective_preserves_differences(self):
        v = np.array([8.1817847, -ROOM, 8.80351565, 0.61851058])
        a, loss = common(v, 0.0001, 0.44094)
        self.assertGreater(loss, 0)
        self.assertTrue(max(abs(a)) < 15.0)
        np.testing.assert_allclose(np.diff(a), np.diff(v))
        self.assertTrue(np.array_equal(common(v, 0.001, 0.12)[0], (v + 0.001) - 0.12))
        with self.assertRaises(ValueError):
            common(np.full(4, 15.0), 0.0, 0.0)
        with self.assertRaises(ValueError):
            common(v, 0.0, float("nan"))

    def test_reset_and_rate(self):
        self.assertEqual(budget(0.2, 0.1, 0.0), 0.1)
        self.assertEqual(budget(0.2, 0.1, 0.1), 0.2)
        self.assertEqual(budget(0.0, 0.1, 0.2), 0.0)
        self.assertEqual(budget(-0.2, 0.1, 0.2), -0.1)
