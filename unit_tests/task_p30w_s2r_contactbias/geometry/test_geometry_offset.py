import unittest
import numpy as np
from s2r_contactbias.geometry_math import calf_shift
class Tests(unittest.TestCase):
    def test_order(self):
        q=np.arange(16,dtype=float)
        z=calf_shift(q,np.arange(1,5))
        np.testing.assert_array_equal(q,np.arange(16))
        np.testing.assert_array_equal(z-q,[0,0,1,0,0,0,2,0,0,0,3,0,0,0,4,0])
    def test_shape(self):
        with self.assertRaises(ValueError):calf_shift(np.zeros(16),np.zeros(3))
    def test_finite(self):
        with self.assertRaises(ValueError):calf_shift(np.zeros(16),np.full(4,np.nan))
