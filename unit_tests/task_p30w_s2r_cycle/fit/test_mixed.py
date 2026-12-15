import unittest
import numpy as np
from s2r_cycle import mixed
class Mixed(unittest.TestCase):
    def test_interaction(self):
        self.assertTrue(callable(mixed.expand))
        x=np.zeros((8,20,16))
        y=mixed.expand(x)
        x[6:,0,0:2]=[5,7]
        z=mixed.expand(x)
        np.testing.assert_array_equal(y[:6],z[:6])
        self.assertTrue(35. in z[6])
        self.assertEqual(z.shape,(8,320+4*136))
    def test_overlap(self):
        self.assertTrue(callable(mixed.guard))
        intervals=[(0,1_000_000_000),(1_500_000_000,2_000_000_000)]
        self.assertTrue(mixed.guard(intervals))
        for bad in [[(0,20),(20,45)],[(5,1)],intervals+[(0,1)]]:
            with self.assertRaises(ValueError):mixed.guard(bad)
