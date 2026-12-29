import unittest
import numpy as np
from mid_times import reconstruct, joblist, extract, assess


class Traces(unittest.TestCase):
    def test_zero_and_tail(self):
        y = np.linspace(0.0, 0.18, 19)
        y = np.concatenate((y, np.linspace(0.18, 0.28, 6)[1:], np.full(70, 0.35)))
        self.assertEqual(len(y), 94)
        v = np.r_[np.ones(18) * 0.5, np.zeros(75)]
        a = reconstruct(y, v)
        self.assertAlmostEqual(a["at_zero"], 0)
        self.assertAlmostEqual(a["first100"], np.degrees(0.1))
        self.assertAlmostEqual(a["later"], np.degrees(0.07))
        self.assertAlmostEqual(a["error"], np.degrees(0.17))
        y[-1] = np.nan
        with self.assertRaises(ValueError):
            reconstruct(y, v)
        with self.assertRaises(ValueError):
            reconstruct(np.zeros(94), np.ones(93))

    def test_full_cases(self):
        tasks = joblist()
        self.assertEqual(len(tasks), 4800)
        for job in (tasks[0], tasks[-1]):
            z = extract(job)
            r = assess(job, z)
            self.assertAlmostEqual(
                r["at_zero"] + r["first100"] + r["later"], r["error"]
            )
            z["physical_sha"] = np.array("0" * 64)
            with self.assertRaises(ValueError):
                assess(job, z)
