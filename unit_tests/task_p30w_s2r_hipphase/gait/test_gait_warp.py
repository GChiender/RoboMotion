import unittest
import numpy as np
from s2r_hipphase.gait_math import warped

class Warp(unittest.TestCase):
    def setUp(self):
        self.p=[(120,110),(620,660),(1120,1210),(1620,1760)]
    def test_scale(self):
        first,full=warped([120,370,620,1620],self.p)
        np.testing.assert_array_equal(first,[110,360,610,1610])
        np.testing.assert_array_equal(full,[110,385,660,1760])
    def test_no_drift(self):
        a,b=warped([120,370,620,1620],[(r,r+5) for r,s in self.p])
        np.testing.assert_array_equal(a,[125,375,625,1625])
        np.testing.assert_array_equal(a,b)
    def test_left(self):
        with self.assertRaises(ValueError):warped([0],self.p)
    def test_right(self):
        with self.assertRaises(ValueError):warped([1621],self.p)
    def test_order(self):
        with self.assertRaises(ValueError):warped([650,550],self.p)
    def test_sample(self):
        with self.assertRaises(ValueError):warped([650,np.nan],self.p)
    def test_gap(self):
        with self.assertRaises(ValueError):warped([650],self.p+[(2120,2990)])
    def test_short(self):
        with self.assertRaises(ValueError):warped([650],self.p[:3])
