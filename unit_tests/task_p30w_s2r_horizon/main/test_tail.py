import unittest
import numpy as np
from s2r_horizon.tail import blend

class Segments(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((4,16,6))
        self.b=np.arange(4*16*6).reshape(self.a.shape)+1
    def test_wheel_all_fields(self):
        t=blend(self.a,self.b,'wheel')
        np.testing.assert_array_equal(t[:,12:],self.b[:,12:])
        np.testing.assert_array_equal(t[:,:12],0)
        self.assertFalse(self.a.any())
    def test_identity(self):
        np.testing.assert_array_equal(blend(self.a,self.b,'sim'),self.a)
    def test_leg(self):
        np.testing.assert_array_equal(blend(self.a,self.b,'leg')+blend(self.a,self.b,'wheel'),self.b)
    def test_limits(self):
        with self.assertRaises(ValueError):blend(self.a,self.b[:,:,:5],'leg')
    def test_no_nan(self):
        self.a[0,0,0]=np.nan
        with self.assertRaises(ValueError):blend(self.a,self.b,'hip')
