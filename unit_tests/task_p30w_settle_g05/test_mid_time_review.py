import unittest
import numpy as np
from mid_time_review import describe, aggregate, difference, verify_keys, timing


class TimingReview(unittest.TestCase):
    def test_late_recovery_and_timing(self):
        y = np.zeros(373)
        y[72:] = -2.0
        y[92] = -2.01
        y[-1] = -2.011
        t = timing(y, 0)
        self.assertEqual(
            (t["first_gt2_ms"], t["last_gt2_ms"], t["samples_gt2"]), (100, 1500, 2)
        )
        self.assertAlmostEqual(t["peak_5ms"], 2.011)
        self.assertEqual(timing(np.zeros(373), 1.5)["first_gt2_ms"], -1)
        for z in (y[1:], np.full(373, np.nan)):
            with self.assertRaises(ValueError):
                timing(z, 1)

    def test_groups_and_abs(self):
        def sample(a, b, c):
            return describe(
                dict(
                    at_zero=a,
                    first100=b,
                    later=c,
                    coast=b + c,
                    error=a + b + c,
                    rate=0.36,
                    peak_5ms=4,
                )
            )

        a, b, c, d = (
            sample(0.8, 1.21, -1),
            sample(-0.5, -1, -1),
            sample(-2, -0.3, -1),
            sample(-2.5, 1, 2),
        )
        self.assertEqual(
            [x["path"] for x in (a, b, c, d)], ["010", "001", "011", "100"]
        )
        self.assertEqual(a["widened"], 1)
        self.assertEqual(c["reversed"], 0)
        self.assertEqual(d["reversed"], 1)
        x = aggregate([a, b, c, d])
        self.assertEqual((x["out0"], x["out100"], x["out_end"]), (1, 2, 2))
        self.assertEqual((x["late_cross"], x["recover100"], x["recover0"]), (1, 1, 1))
        self.assertAlmostEqual(x["mae_later_bad"], 1)
        q = difference(b, c)
        self.assertAlmostEqual(
            q["diff0"] + q["diff100"] + q["diff_later"], q["diff_end"]
        )
        self.assertAlmostEqual(q["diff_end"], c["error"] - b["error"])
        with self.assertRaises(ValueError):
            describe({**c, "error": 0.01})
        with self.assertRaises(ValueError):
            aggregate([])

    def test_no_partial_or_duplicated_grid(self):
        from mid_times import joblist

        grid = [(t, i, m) for t, i, _, m, *_ in joblist()]
        verify_keys(grid)
        for bad in (grid[:-1], grid + [grid[1]], grid[:-1] + [grid[0]]):
            with self.assertRaises(ValueError):
                verify_keys(bad)
