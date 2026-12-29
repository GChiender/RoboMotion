import unittest
import numpy as np
from archived_imu import subsets, compare


class RecordedTurn(unittest.TestCase):
    def test_interval_and_units(self):
        t = np.arange(502, dtype=np.int64) * 5_000_000 + 1_300_000_000_000
        y = np.arange(len(t)) * np.pi * 0.005
        a = np.zeros((len(t), 10))
        a[:, 5] = np.pi
        a[:, 8] = np.sin(y / 2)
        a[:, 9] = np.cos(y / 2)
        for r in compare(a, t):
            self.assertAlmostEqual(r["angle_deg"], 450.9)
            self.assertAlmostEqual(r["final_delta_deg"], 0.0)
            self.assertAlmostEqual(r["peak_delta_deg"], 0.0)
        b = t.copy()
        b[5:] += 10_000_000
        with self.assertRaises(ValueError):
            compare(a, b)
        a[10] = a[9]
        with self.assertRaises(ValueError):
            compare(a, t)

    def test_all_phases_use_same_endpoints(self):
        t = np.arange(19, dtype=np.int64) * 5000000
        q = subsets(t)
        self.assertEqual(len(q), 6)
        for a in q.values():
            self.assertEqual(a[0], 0)
            self.assertEqual(a[-1], 18)
            self.assertTrue((np.diff(a) > 0).all())
        np.testing.assert_array_equal(q["last_seen"], [0, 4, 8, 12, 16, 18])
