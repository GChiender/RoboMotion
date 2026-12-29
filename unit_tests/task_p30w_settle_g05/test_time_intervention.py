import unittest
import numpy as np
from time_intervention import inputs, observe, audit, allocate, contrast
from segment_delay import BITS


class Matrix(unittest.TestCase):
    def test_cross_term_exact_and_covered(self):
        v = {
            k: 1.0
            + 2 * int(k[0])
            - 3 * int(k[2])
            + 4 * int(k[1]) * int(k[2])
            + 6 * int(k[0]) * int(k[1]) * int(k[2])
            for k in BITS
        }
        np.testing.assert_allclose(allocate(v), [4, 4, 1])
        for broken in ({**v, "011": np.nan}, {k: v[k] for k in BITS[:-1]}):
            with self.assertRaises(ValueError):
                allocate(broken)

    def test_existing_largest_delay(self):
        data = inputs()
        self.assertEqual(len(data), 600)
        j = next(t for t in data if t[0] == 88 and t[1] == 0.9)
        z = observe(j)
        s = audit(j, z)
        c = contrast(j, s)
        self.assertEqual(c["major"], "history")
        self.assertAlmostEqual(c["full"], 4.0237217179557855, 6)
        self.assertAlmostEqual(
            c["history_zero"] + c["history_100"] + c["history_later"], 4.4114, 3
        )
        self.assertEqual(c["coast_zero"], 0.0)
        z["yaw"][5, 23] += 0.1
        with self.assertRaises(ValueError):
            audit(j, z)
