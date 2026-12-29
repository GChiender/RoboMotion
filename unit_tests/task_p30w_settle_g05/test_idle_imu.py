import unittest
import numpy as np
from idle_imu import result, damped, run, sequence, confirm
from review import BASE, rows
from rebound import SLOW
from guard_review import ident


class Available(unittest.TestCase):
    def test_window_and_no_future(self):
        t = np.arange(15, 36, 5)
        self.assertEqual(sequence(t, t, 40, 35)[-1], 35)
        for ts, q in (
            (t + 5, 35),
            (t[:-1], 35),
            (np.array([15, 20, 30, 30, 35]), 35),
            (t, 36),
        ):
            with self.assertRaises(ValueError):
                sequence(ts, ts, 40, q)
        for n in range(1, 5):
            self.assertAlmostEqual(damped(t, n, True), 35 - 2.5 * n)
            self.assertAlmostEqual(damped(-t, n, True), -35 + 2.5 * n)
            self.assertEqual(damped(t[::-1], n, True), 15)
            self.assertAlmostEqual(damped(t[::-1], n, False), 15 + 2.5 * n)
        self.assertEqual(damped([1, 2, 3, 4, -1], 4, False), 0.0)
        for bad in ([1, 1, 1, np.nan, 1], [0] * 4):
            with self.assertRaises(ValueError):
                damped(bad, 1, True)

    def test_unchanged_entrance_and_data(self):
        job = ("cap_4", "all_4ms", SLOW)
        d, p, info = run(job)
        a = result(job, d, p, info)
        pre = next(
            r
            for r in rows(BASE / "rebound.csv")
            if r["version"] == "bound" and ident(r) == ("all_4ms", SLOW)
        )
        self.assertEqual(a["initial_mit"], pre["initial_mit"])
        confirm(d)
        d["used"][-1, -2] += 0.01
        with self.assertRaises(ValueError):
            confirm(d)
