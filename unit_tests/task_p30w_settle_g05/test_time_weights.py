from time_weights import integral, intervals, timing, sensors, slip, collect
from review import BASE, load_trace, rows
import numpy as np
import unittest


class Timestamp(unittest.TestCase):
    def test_integer_epoch(self):
        ts = np.array([0, 5000001, 9999998, 15000000], dtype=np.int64)
        rate = [0, 1, -1, 1]
        np.testing.assert_array_equal(
            intervals(ts), intervals(ts + 1_800_000_000_000_000_000)
        )
        self.assertAlmostEqual(
            integral(rate, intervals(ts))[-1], np.degrees(0.0025000005)
        )
        for d in [ts[:1], ts[::-1], ts.astype(float), np.array([1, 1, 3])]:
            with self.assertRaises(ValueError):
                intervals(d)

    def test_first_crossing(self):
        y = np.array([1.0, 2.0, 3.0, 5.0, 6.0])
        shifts = np.array(
            [[0, 0, 0, 0, 0], [0, 0, 2, 0, 0], [0, 0, 0, -1, 0], [0, 4, 0, 0, 0.0]]
        )
        self.assertEqual(slip(5, 3, 4, y, shifts), dict(same=2, early=1, not_yet=1))
        self.assertEqual(slip(-5, 3, 4, -y, -shifts), dict(same=2, early=1, not_yet=1))

    def test_compare_weights(self):
        values = np.arange(13) * 0.1
        t = np.ones(17) * 0.005
        z = timing(values, t, t)
        np.testing.assert_array_equal(z, np.zeros((6, 3)))
        t[-1] += 0.001
        z = timing(values, t, t * 0 + 0.005)
        self.assertAlmostEqual(z[-1, -1], np.degrees(0.001 * 1.15))
        self.assertAlmostEqual(abs(z[:-1]).sum(), 0.0)
        with self.assertRaises(ValueError):
            timing(values, t[:3], t[:3])

    def test_records(self):
        report, sets = collect()
        self.assertEqual(len(report), 10)
        self.assertEqual(set(sets), {"D04", "D05"})
        d = load_trace(BASE / "clock_traces" / "settle_all_4ms.npz")
        w, y = sensors(d)
        self.assertEqual(len(w), 1 + int(d["off"]) * 4)
        self.assertEqual(len(y), int(d["off"]))
