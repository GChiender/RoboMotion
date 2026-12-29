import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from clearance_step import plans, project, readback, jobs, execute, rebuild, MODE


class CheckReset(unittest.TestCase):
    def test_orthogonal_to_timing(self):
        d = plans(-0.36)
        self.assertEqual(len(d), len(MODE))
        for k in (1, 2):
            for sign in (-1, 1):
                a = d["hold", k, sign]
                b = d["switch", k, sign]
                np.testing.assert_array_equal(a[1::2], b[1::2])
                np.testing.assert_array_equal(a[::2], -b[::2])
                np.testing.assert_array_equal(a, -d["hold", k, -sign])
                self.assertEqual(a.shape, (18, 16))
                self.assertTrue((a != 0).all())
                expected, hits = project(a)
                self.assertEqual(int(hits.sum()), 12 if k == 2 else 0)
                self.assertEqual((abs(expected[-1]) > 0.25).sum(), 12 if k == 2 else 0)
        with self.assertRaises(ValueError):
            project(np.zeros((20, 16)))

    def test_case(self):
        j = jobs()[0]
        with TemporaryDirectory() as path:
            t = Path(path)
            execute((j, t))
            a = readback(j, t)
            self.assertEqual(len(a), 9)
            self.assertTrue(all(r["issue"] == 0 for r in a))
            self.assertEqual(a[0]["rate_limited"], 0)
            self.assertEqual(a[0]["reset_above"], 0)
            self.assertEqual(a[-1]["rate_limited"], 252)
            self.assertGreater(a[-1]["after_load"], 0.0)
            bad = t / next(t.glob("*.npz")).name
            with np.load(bad, allow_pickle=False) as raw:
                b = dict(raw)
            b["delta"][3, 18, 5] = 1.0e-5
            with self.assertRaises(ValueError):
                rebuild(j, b)
