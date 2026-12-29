import unittest
from itertools import product
import numpy as np
import crossover as cross


class Crossover(unittest.TestCase):
    def test_synergy_splits_over_orders(self):
        values = {
            (x, y, z): 6 + x + 2 * y + 3 * z + 3 * x * y * z + 2 * x * y
            for x, y, z in product((0, 1), repeat=3)
        }
        mean, bounds = cross.effects(values)
        np.testing.assert_allclose(mean, [3, 4, 4])
        np.testing.assert_allclose(bounds, [[1, 6], [2, 7], [3, 6]])

    def test_incomplete_group_fails(self):
        with self.assertRaises(ValueError):
            cross.effects({(0, 0, 0): 0.0, (1, 1, 1): 1.0})

    def test_mixed_block_preserves_caps(self):
        a = np.zeros((2, 16, 6))
        b = np.ones_like(a)
        block = cross.splice(a, b)
        self.assertTrue((block[:, :12] == 0).all())
        self.assertTrue((block[:, 12:] == 1).all())
        b[1, 12:, 3:] = 9
        self.assertTrue((block[:, 12:] == 1).all())

    def test_eight_full_branches(self):
        rows, diff = cross.compare((1.3, 1, 151))
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r["matched"] for r in rows), 2)
        self.assertAlmostEqual(
            diff["total_tail_deg"], sum(diff[k + "_order_mean"] for k in cross.KEYS)
        )
