import unittest
import numpy as np
from s2r_wheelphase.phase_math import MS,shift_wheels
class ShiftTest(unittest.TestCase):
    def setUp(self):
        self.mt=np.arange(20)*2*MS
        self.u=np.ones((5,16,6))
        self.m=np.broadcast_to(np.arange(20)[:,None,None],(20,16,6)).copy()
        self.g=np.arange(5)*(MS//2)+12*MS
    def test_arrival(self):
        out=shift_wheels(self.g,self.u,self.mt,self.m,10*MS)
        np.testing.assert_array_equal(out[:,12,0],[1,1,1,1,2])
        np.testing.assert_array_equal(out[:,:12],self.u[:,:12])
        self.assertTrue(np.all(self.u==1))
    def test_before_arrival(self):
        out=shift_wheels(self.g-1,self.u,self.mt,self.m,10*MS)
        np.testing.assert_array_equal(out[:,15,4],[0,1,1,1,1])
    def test_short(self):
        with self.assertRaises(ValueError):shift_wheels(self.g,self.u,self.mt,self.m,13*MS)
    def test_future(self):
        with self.assertRaises(ValueError):shift_wheels(self.g,self.u,self.mt,self.m,-MS)
    def test_gap(self):
        self.mt[6:]+=3*MS
        with self.assertRaises(ValueError):shift_wheels(self.g,self.u,self.mt,self.m,0)
    def test_empty(self):
        with self.assertRaises(ValueError):shift_wheels(self.g[:0],self.u[:0],self.mt,self.m,0)
