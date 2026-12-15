import unittest
import numpy as np
from s2r_dispatch.initial import choose, strict, block_weights
from s2r_dispatch.initial_result import differences

class Pairs(unittest.TestCase):
    def test_gap(self):
        stamps=np.array([0,1,3,8,10],dtype=np.int64)*1_000_000
        with self.assertRaises(ValueError):strict(stamps,np.ones((5,2)),10_000_000,np.array([2,4,8])*1_000_000,4)
    def test_nonfinite(self):
        q=np.ones((2,3,2,3));q[1,0,0,0]=np.nan
        with self.assertRaises(ValueError):choose(q)
    def test_tie(self):
        q=np.ones((2,3,2,3))
        self.assertEqual(choose(q)[0],0)
    def test_interval_identity(self):
        a=np.arange(19*13).reshape(13,19)*.03
        x=differences(a,a,block_weights([7,6]))
        np.testing.assert_array_equal(x[:,2:],0.)
    def test_constant_shift(self):
        a=np.ones((17,19))
        x=differences(a,a*3.,block_weights([17]))
        np.testing.assert_array_equal(x[:,2:5],2.)
        np.testing.assert_array_equal(x[:,6],17.)
