import unittest
from fixed_time import clean, cases
import numpy as np


class Fixed(unittest.TestCase):
    def test_ulp_only(self):
        x = np.array(
            [0.0, -0.36, -np.nextafter(1.3, np.inf), np.nextafter(1.3, np.inf)]
        )
        np.testing.assert_array_equal(clean(x), [0.0, -0.36, -1.3, 1.3])
        self.assertGreater(x[-1], 1.3)
        for v in (np.inf, np.nan, -np.inf, 1.300000000000001, -1.300000000000001):
            with self.assertRaises(ValueError):
                clean([v])

    def test_pair_scope(self):
        self.assertEqual(len(cases()), 36)
        self.assertEqual(len(set(cases())), 36)
