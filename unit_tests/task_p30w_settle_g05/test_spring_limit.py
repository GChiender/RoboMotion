import unittest
import numpy as np
from spring_limit import retreat, select_wheel


class ContactBudget(unittest.TestCase):
    def test_virtual_work(self):
        for rule in ["calf", "pair"]:
            q = np.array([0.8, -1.6])
            unit = np.array([-0.5, 1])
            u = np.array(
                [
                    [0.77, 0.0, 0.0, 700.0, 17.0, 110.0],
                    [-1.45, 0.0, 0.0, 700.0, 17.0, 110.0],
                ]
            )
            dx = retreat(u, q, 0.20, 250.0, rule)
            self.assertLess(dx[1], 0.0)
            self.assertAlmostEqual(unit @ (u[:, 3] * (u[:, 0] + dx - q)), 50.0)
            if rule == "calf":
                self.assertEqual(dx[0], 0)
            else:
                self.assertAlmostEqual(dx[0], -0.5 * dx[1])
            self.assertFalse(retreat(u, q, 0.2, 1000.0, rule).any())
            with self.assertRaises(ValueError):
                retreat(u, q, 0.0, 200.0, rule)

    def test_predictive_gate(self):
        now = np.array([0.3, 0.28, 0.31, 0.30])
        after = np.array([0.29, 0.30, 0.27, 0.27])
        target = np.array([0.31, 0.32, 0.27, 0.29])
        np.testing.assert_array_equal(
            select_wheel(now, after, target, "moving"), [False, True, False, False]
        )
        np.testing.assert_array_equal(
            select_wheel(now, after, target, "target"), [True, True, False, False]
        )
        with self.assertRaises(ValueError):
            select_wheel(now, after, target, "bad")
