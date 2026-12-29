import unittest
import numpy as np
from from_stand import Stand, classify, sweep
from heading_total import Braked


class RestTests(unittest.TestCase):
    def test_no_rounding_and_positive_left(self):
        for deg in (10.0, -15.0, 30.0, 360.0, 1080.0):
            plan = Stand(deg, Braked())
            self.assertAlmostEqual(plan.target, np.radians(deg))
            self.assertGreater(
                plan.next(0, np.zeros(3), np.array([0.0, 0.0, -1.0])) * deg, 0.0
            )
            self.assertEqual(plan.next(2, np.zeros(3), np.array([0.0, 0.0, -1.0])), 0.0)
            self.assertEqual(plan.status, "missing")
            self.assertEqual(plan.next(1, np.zeros(3), np.array([0.0, 0.0, -1.0])), 0.0)

    def test_invalid_and_cancel(self):
        for x in [0.0, np.nan, np.inf, -np.inf, True]:
            with self.assertRaises(ValueError):
                Stand(x, Braked())
        for cancel in (True, False):
            plan = Stand(30.0, Braked())
            self.assertEqual(
                plan.next(0, np.zeros(3), np.array([0.0, 0.0, 1.0]), cancel=cancel), 0.0
            )
            self.assertEqual(plan.status, "cancelled" if cancel else "invalid")

    def test_scope(self):
        self.assertEqual(len(sweep()), 48)
        self.assertEqual(len(set(sweep())), 48)
        self.assertEqual(classify(dict(status="missing")), "missing")
        a = dict(
            status="released",
            short_deg=2.0,
            error_deg=-2.0,
            quiet1500=1,
            quiet4000=1,
            peak_wz=1.30,
            peak_heading=1.3,
            clips=0,
            pre=0,
            wheel=0,
        )
        self.assertEqual(classify(a), "ok")
        for k, v in [
            ("short_deg", 2.000001),
            ("error_deg", -2.01),
            ("quiet4000", 0),
            ("peak_heading", 1.300003),
            ("peak_wz", np.nan),
            ("pre", 1),
            ("clips", 1),
        ]:
            with self.subTest(k=k):
                self.assertNotEqual(classify({**a, k: v}), "ok")
