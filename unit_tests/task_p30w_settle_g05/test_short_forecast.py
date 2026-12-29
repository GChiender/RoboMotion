from short_forecast import Small, pending, run_one
from fine_heading import record, compare
from review import BASE, rows
import numpy as np
import unittest


class Bounds(unittest.TestCase):
    def test_veto(self):
        for s in (-1, 1):
            r = lambda d, w, h: pending(s, s * d, s * w, s * h)
            self.assertTrue(r(0.011, 0.3, 0.002))
            self.assertFalse(r(0.003, 0.3, 0.002))
            self.assertFalse(r(0.011, 0.3, 0.004))
            self.assertFalse(r(0.011, 0.3, -0.002))
            self.assertFalse(r(0.011, -0.3, 0.002))
            self.assertFalse(r(0.011, 0.3, float("nan")))

    def test_causal_example(self):
        x = run_one(("all_4ms", 0.5, 60))
        ref = next(
            r
            for r in rows(BASE / "stand200/all_4ms.csv")
            if r["mu"] == "0.5" and r["target"] == "60"
        )
        self.assertEqual(x["held"], 1)
        self.assertAlmostEqual(x["active_s"], float(ref["active_s"]) + 0.02)
        self.assertEqual(x["target"], 60)

    def test_no_resumption(self):
        from heading_total import Braked

        p = Small(60, Braked())
        for k in range(3):
            self.assertEqual(
                p.next(k, np.array([0, 0, 0.3]), np.array([0, 0, -1.0]), k == 0), 0.0
            )
        self.assertEqual(p.status, "cancelled")
