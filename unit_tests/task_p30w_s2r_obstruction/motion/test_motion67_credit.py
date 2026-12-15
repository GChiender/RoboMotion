import unittest
import numpy as np
from s2r_obstruction.motion_credit import shares

class Credit(unittest.TestCase):
    def test_additive(self):
        x=3+np.arange(32,dtype=float)
        np.testing.assert_array_equal(shares(x), np.array([[1,2,4,8,16]]*3).T)

    def test_interaction(self):
        x=(np.arange(32)&17)==17
        np.testing.assert_array_equal(shares(x.astype(float)),
            np.array([[.5,0.,1.],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.],[.5,0.,1.]]))

    def test_bad(self):
        for bad in [np.zeros(31),np.full(32,np.inf),np.full(32,np.nan)]:
            with self.assertRaises(ValueError):shares(bad)
