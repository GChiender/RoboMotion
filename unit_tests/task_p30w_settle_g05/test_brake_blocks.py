import unittest
import numpy as np
from brake_blocks import marginal, permute, reframe, cases


class Blocks(unittest.TestCase):
    def test_exact_and_interactions(self):
        a = np.arange(32)
        v = 3 * (a & 1) + 6 * ((a & 6) == 6) - 2 * ((a & 8) > 0) + 0.125
        mu, l, h = marginal(v)
        np.testing.assert_allclose(mu, [3.0, 3.0, 3.0, -2.0, 0])
        np.testing.assert_allclose(mu, permute(v))
        self.assertAlmostEqual(mu.sum(), v[-1] - v[0])
        self.assertEqual((l[2], h[2]), (0.0, 6.0))
        for x in [v[:-1], np.repeat(np.nan, 32), v[:, None]]:
            with self.assertRaises(ValueError):
                marginal(x)

    def test_reframe(self):
        v = np.array([0.06, 0.23, -0.04])
        np.testing.assert_allclose(reframe(v, 0, np.pi / 2), [-0.23, 0.06, -0.04])
        np.testing.assert_array_equal(v, reframe(v, 1.0, 1.0))
        self.assertEqual(len(set(cases())), 60)
