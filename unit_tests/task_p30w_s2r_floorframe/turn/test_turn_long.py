import unittest
import numpy as np
from s2r_floorframe.turn_long import first
class Persistence(unittest.TestCase):
    def setUp(self):
        self.t=2**60+np.arange(22)*5_000_000
        self.v=np.r_[np.ones(8),0.,np.ones(10),0.,1.,0.]
    def test_strict(self):
        self.assertIsNone(first(self.t,self.v,1,10))
    def test_persistent(self):
        self.assertEqual(first(self.t,self.v,.5,10),self.t[9])
    def test_exact(self):
        self.assertEqual(first(self.t[:18],self.v[:18],.5,10),self.t[9])
    def test_short(self):
        self.assertIsNone(first(self.t[:17],self.v[:17],.5,10))
    def test_gap(self):
        self.t[-1]+=6000000
        with self.assertRaises(ValueError):first(self.t,self.v,.5,10)
    def test_bad_value(self):
        self.v[2]=np.nan
        with self.assertRaises(ValueError):first(self.t,self.v,.5,10)
