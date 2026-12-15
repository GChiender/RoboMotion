import unittest
import numpy as np
from s2r_hipphase.sample import past,ages,mix
class Past(unittest.TestCase):
    def setUp(self):self.t=np.arange(0,20000000,2000000,dtype=np.int64)
    def test_coincident(self):self.assertEqual(past(self.t,np.array([8000000]),0,3000000)[0],3)
    def test_skip(self):self.assertEqual(past(self.t,np.array([8100000]),1,3000000)[0],3)
    def test_gap(self):
        with self.assertRaises(ValueError):past(self.t,np.array([8000000]),1,3000000)
    def test_reverse(self):
        with self.assertRaises(ValueError):past(self.t[::-1],np.array([9000000]),0,5000000)
    def test_early(self):
        with self.assertRaises(ValueError):past(self.t,np.array([0]),0,5000000)
    def test_bad(self):
        with self.assertRaises(ValueError):past(self.t,np.array([5500000]),-1,3000000)
    def test_clock(self):self.assertEqual(ages(self.t,self.t[1:]+550000,0,4000000),1)
    def test_round_up(self):self.assertEqual(ages(self.t,self.t[1:]+1250000,0,4000000),3)
    def test_round_skip(self):self.assertEqual(ages(self.t,self.t[1:]+1250000,1,4000000),7)
class Substitution(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros(16);self.y=np.arange(1.,17.)
    def test_hip(self):np.testing.assert_array_equal(mix(self.x,self.y,1),np.r_[self.y[:4],np.zeros(12)])
    def test_legs(self):np.testing.assert_array_equal(mix(self.x,self.y,2),np.r_[np.zeros(4),self.y[4:12],np.zeros(4)])
    def test_wheel(self):np.testing.assert_array_equal(mix(self.x,self.y,4),np.r_[np.zeros(12),self.y[-4:]])
    def test_noimu(self):np.testing.assert_array_equal(mix(self.x,self.y,8),self.x)
    def test_all(self):np.testing.assert_array_equal(mix(self.x,self.y,15),self.y)
    def test_bad(self):
        with self.assertRaises(ValueError):mix(self.x,self.y,-1)
    def test_nan(self):
        self.y[1]=np.nan
        with self.assertRaises(ValueError):mix(self.x,self.y,1)
