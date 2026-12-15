import unittest,numpy as np
from s2r_visibility.brake_filter import filtered

class Sensor(unittest.TestCase):
    def test_later_not_consumed(self):
        a=np.array([[1.,2.,3.],[3.,4.,5.],[np.nan]*3])
        np.testing.assert_array_equal(filtered(a,1,0),[3,4,5])
    def test_exponential(self):
        a=np.array([[0.,0.,1.],[1.,2.,1.]])
        np.testing.assert_allclose(filtered(a,1,5),[1-np.exp(-.1),2*(1-np.exp(-.1)),1])
    def test_invalid(self):
        with self.assertRaises(ValueError):filtered(np.zeros((4,3)),4,0)
        with self.assertRaises(ValueError):filtered(np.zeros((4,3)),1,-1)
