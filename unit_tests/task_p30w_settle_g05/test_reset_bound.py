import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from clearance_step import plans, project, jobs
from reset_bound import limited, run


class End(unittest.TestCase):
    def test_bounds(self):
        for sign in (-1, 1):
            data = np.ones((18, 16)) * sign * 10
            x = limited(data)
            a = project(x)[0]
            np.testing.assert_allclose(a[-3:, 0], np.arange(3, 0, -1) * 0.25 * sign)
            self.assertLessEqual(
                abs(np.diff(np.vstack((np.zeros(16), a, np.zeros(16))), axis=0)).max(),
                0.25 + 1.0e-12,
            )
        with self.assertRaises(ValueError):
            limited(np.zeros((17, 16)))
        data[0, 1] = np.nan
        with self.assertRaises(ValueError):
            limited(data)

    def test_coverage(self):
        for rate in (-0.36, 0.36):
            for (kind, n, sign), a in plans(rate).items():
                x = project(a)[0]
                y = project(limited(a))[0]
                np.testing.assert_array_equal(x[:-1], y[:-1])
                self.assertEqual(
                    bool(np.max(abs(x - y)) > 1e-10), kind == "hold" and n == 2
                )

    def test_profile(self):
        j = jobs()[0]
        with TemporaryDirectory() as d:
            result = run((j, Path(d)))
            self.assertEqual(len(result), 2)
            for r in result:
                self.assertEqual(r["issue"], 0)
                self.assertGreater(r["base_reset"], 0.25)
                self.assertLessEqual(r["end_reset"], 0.25 + 1e-12)
