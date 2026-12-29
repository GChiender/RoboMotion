import unittest
import numpy as np


class Slow(unittest.TestCase):
    def test_cli_is_not_normalized_stick(self):
        from slow_check import inputs

        v = np.zeros((60, 3))
        v[10:40, 2] = 0.18
        x = inputs(v)
        np.testing.assert_array_equal(x, v)
        self.assertEqual(float(x[10, 2]), 0.18)
        v[32, 1] = 0.1
        with self.assertRaises(ValueError):
            inputs(v)

    def test_time_gaps_do_not_get_interpolated(self):
        from slow_check import gather

        t = np.arange(21, dtype=np.int64) * 2000000
        d = dict(state_board_ns=t, state=np.zeros((21, 16, 8)))
        d["state"][:, :, 5] = 4096
        z = gather(d, "state", np.array([1000000, 21000000, 40000000]))
        np.testing.assert_array_equal(z, [0, 10, 20])
        t[10] += 2900000
        with self.assertRaises(ValueError):
            gather(d, "state", np.array([1000000, 21000000, 40000000]))
