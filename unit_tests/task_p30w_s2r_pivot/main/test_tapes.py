import unittest
import numpy as np
from s2r_pivot.tapes import combined
class Tapes(unittest.TestCase):
    def setUp(self):
        self.tx=np.arange(10,dtype=np.int64)*2_000_000
        self.t=np.arange(8,12,dtype=np.int64)*1_000_000
        self.delay=np.array([4_000_000]*4+[0]*12,dtype=np.int64)
        self.sim=np.zeros((len(self.t),16,6))
        self.real=np.broadcast_to(np.arange(10.)[:,None,None],(10,16,6))
    def call(self,arm):
        return combined(self.t,self.delay,9_000_000,self.sim,self.tx,self.real,arm)
    def test_publication_before_delivery(self):
        y=self.call('all')
        np.testing.assert_array_equal(y[:,0,0],[0,0,0,0])
        np.testing.assert_array_equal(y[:,12,0],[0,0,5,5])
    def test_axis_groups(self):
        legs=self.call('legs')
        wheels=self.call('wheels')
        self.assertFalse(np.any(legs[:,12:]) or np.any(wheels[:,:12]))
        np.testing.assert_array_equal(legs+wheels,self.call('all'))
        self.assertFalse(np.any(self.call('free')) or np.any(self.sim))
        self.assertEqual(legs[-1,11,2],5)
    def test_invalid(self):
        with self.assertRaises(ValueError):self.call('unknown')
        self.tx[7:]+=4_000_000
        with self.assertRaises(ValueError):self.call('legs')
    def test_exact_delivery(self):
        self.t+=3_000_000
        np.testing.assert_array_equal(self.call('all')[:,3,2],[0,0,0,5])
