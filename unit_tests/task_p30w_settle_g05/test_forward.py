"""The G04 policy has a different input. Only deterministic preflight here."""

import unittest
import numpy as np
from forward_only import observe, check_forward, nominal


class ShapeAndReturn(unittest.TestCase):
    def test_observations_and_episode_costs(self):
        a = nominal()
        self.assertEqual(len(a), 200)
        demo = [observe(a[i]) for i in [0, 99, 199]]
        for item in demo:
            self.assertEqual(item[1].shape, (18, 271))
            self.assertEqual(item[2].shape, (18,))
            self.assertLess(item[0]["return_delta"], 1e-8)
        b = check_forward(demo, allow_subset=True)
        self.assertTrue(b["deterministic_refused"])
        self.assertFalse(b["optimizer"])
        self.assertEqual(b["actions"], 0)
        self.assertEqual(b["value_nonzero"], 0)
        with self.assertRaises(ValueError):
            check_forward(demo)
        demo[0][1][4, 0] = np.nan
        with self.assertRaises(ValueError):
            check_forward(demo, allow_subset=True)
