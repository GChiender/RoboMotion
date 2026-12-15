import unittest
import numpy as np
from s2r_wheelphase.phase_math import frozen,decision
class Freeze(unittest.TestCase):
    def setUp(self):
        self.v=np.broadcast_to(np.arange(7)[:,None,None],(7,16,6)).copy()
        self.t=np.arange(7)*3
    def test_freeze(self):
        x=frozen(self.v,self.t,11,2)
        np.testing.assert_array_equal(x[:,2,0],[0,1,2,3,3,3,3])
        np.testing.assert_array_equal(x[:,:2],self.v[:,:2])
        np.testing.assert_array_equal(x[:,3:],self.v[:,3:])
        self.assertEqual(self.v[-1,2,0],6)
    def test_inclusive(self):self.assertEqual(frozen(self.v,self.t,3,8)[1,8,0],0)
    def test_first(self):
        with self.assertRaises(ValueError):frozen(self.v,self.t,0,8)
    def test_missing(self):
        with self.assertRaises(ValueError):frozen(self.v,self.t,20,0)
    def test_axis(self):
        with self.assertRaises(ValueError):frozen(self.v,self.t,4,-1)
    def test_time(self):
        with self.assertRaises(ValueError):frozen(self.v,self.t[::-1],4,8)
class Verdict(unittest.TestCase):
    def test_none(self):self.assertEqual(decision(None),'unpaired')
    def test_uncertain(self):self.assertEqual(decision((5,4,6,False)),'uncertain')
    def test_earlier(self):self.assertEqual(decision((-6,-8,-5,False)),'outside')
    def test_inside(self):self.assertEqual(decision((2,0,4,True)),'within')
