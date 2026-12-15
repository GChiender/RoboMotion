from unittest import TestCase
import numpy as np
from s2r_response.sampling import schedule,slices,MS
class Windows(TestCase):
    def test_delayed(self):
        t=np.arange(0,11,2)
        result=schedule(t,4,np.array([4,5,6]),np.array([0,4]))
        np.testing.assert_array_equal(result,[[2,0],[2,0],[3,1]])
    def test_gap(self):
        with self.assertRaises(ValueError):schedule(np.array([0,2,8,9]),4,np.array([1,8]),np.array([0]))
    def test_partial(self):
        t=3+20*MS*np.arange(24,dtype=np.int64)
        np.testing.assert_array_equal(slices(t),[3,3+200*MS])
        with self.assertRaises(ValueError):slices(t[[0,1,3,4,6]])
