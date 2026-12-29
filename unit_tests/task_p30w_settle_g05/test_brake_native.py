import unittest
import numpy as np
from brake_native import jobs, windows, velocity_and_position, past_indices


class OriginalTiming(unittest.TestCase):
    def test_factored_conditions(self):
        k = jobs()
        self.assertEqual(len(k), 480)
        self.assertEqual(len(set(k)), 480)

    def test_disjoint_windows_and_raw_times(self):
        t = np.array([0, 1, 20, 21, 100, 101, 200, 201, 600, 601]) * 1_000_000
        parts = list(windows(t))
        self.assertEqual([m.sum() for _, _, m in parts], [2, 2, 2, 2, 8])
        np.testing.assert_array_equal(
            sum(m.astype(int) for _, _, m in parts[:4]), parts[4][2]
        )

    def test_wheels_are_velocity(self):
        q = np.arange(32.0)
        y = velocity_and_position(q[None])
        np.testing.assert_array_equal(y[0], np.r_[q[:12], q[28:32]])

    def test_expired_or_unsorted_source_rejected(self):
        t = np.arange(0, 14_000_000, 2_000_000, dtype=np.int64)
        out = past_indices(t, 8_000_000, 2, np.repeat([4.0, 0.0], 8))
        np.testing.assert_array_equal(out[0], np.repeat([2, 4], 8))
        for wrong, origin in [(t[::-1], 8_000_000), (t, 3_000_000), (t, 20_000_000)]:
            with self.assertRaises(ValueError):
                past_indices(wrong, origin, 2, np.repeat([4.0, 0.0], 8))
