import unittest
import numpy as np
from s2r_async import wheel as w
class Sequence(unittest.TestCase):
    def test_arrival(self):
        t=np.array([1,3,5])
        np.testing.assert_array_equal(w.held(t,t*2,np.array([1,2,3,4,5])),[2,2,6,6,10])
    def test_prefix(self):
        with self.assertRaises(ValueError):w.held(np.array([2,3]),np.array([4,6]),np.array([1]))
    def test_duplicate(self):
        with self.assertRaises(ValueError):w.held(np.array([2,2]),np.array([4,6]),np.array([2]))
    def test_additive(self):
        np.testing.assert_allclose(w.gains(np.array([10,9,8,7,6,5,4,3])),[1,2,4])
    def test_synergy(self):
        np.testing.assert_allclose(w.gains(np.array([0,0,0,0,0,0,0,3])),[-1,-1,-1])
    def test_mixing(self):
        x=np.zeros((2,16,6))
        y=x+1
        for code in range(8):
            z=w.mix(x,y,code)
            np.testing.assert_array_equal(z[:,:12],int(bool(code&2)))
            np.testing.assert_array_equal(z[:,12:],int(bool(code&1)))
    def test_four(self):
        q=np.array([20-i for i in range(16)])
        np.testing.assert_allclose(w.gains(q),[1,2,4,8])
    def test_invalid(self):
        with self.assertRaises(ValueError):w.gains(np.arange(15))
