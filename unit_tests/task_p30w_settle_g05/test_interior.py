import unittest
import numpy as np
from interior import signal, SWEEP, CASES, trial


class Interior(unittest.TestCase):
    def test_horizon(self):
        for s in (-1, 1):
            v = np.array([1.2, 1.2003]) * s
            a = np.array([1.0918, 1.0918]) * s
            self.assertFalse(signal("local", s, a, v))
            self.assertFalse(signal("queue", s, a, v))
            self.assertTrue(signal("midpoint", s, a, v))
            self.assertTrue(signal("interval", s, a, v))
            self.assertTrue(signal("double", s, a, v))
            self.assertFalse(signal("interval", -s, a, v))
            self.assertFalse(signal("interval", s, None, v))
            self.assertFalse(signal("interval", s, v, a))
        with self.assertRaises(ValueError):
            signal("bad", 1, a, v)

    def test_holdout_and_first_leg(self):
        self.assertEqual(len(set(CASES)), 6)
        a = trial(("local", "all_4ms", CASES[1]))
        b = trial(("interval", "all_4ms", CASES[1]))
        self.assertEqual(a["prior_sha"], b["prior_sha"])
        self.assertGreater(a["cycle_psi_dot"], 1.3)
        self.assertNotEqual(a["final_mit"], b["final_mit"])
