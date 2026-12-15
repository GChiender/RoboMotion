import unittest
import numpy as np
from s2r_rebound.measure import settled,basis
class Window(unittest.TestCase):
    def setUp(self):self.x=np.zeros((30,46))
    def test_end(self):self.assertEqual(settled(self.x),24)
    def test_inclusive(self):
        self.x[:,12]=.05;self.x[:,7]=.01
        self.assertEqual(settled(self.x),24)
    def test_missing(self):self.assertIsNone(settled(self.x[:24]))
    def test_gap(self):
        self.x[4,12]=.0501
        self.assertEqual(settled(self.x),29)
    def test_no_end(self):
        self.x[7,8]=.011
        self.assertIsNone(settled(self.x))
    def test_nan(self):
        self.x[0,8]=np.nan
        with self.assertRaises(ValueError):settled(self.x)
    def test_left(self):np.testing.assert_allclose(np.array([1.,0.])@basis(np.array([0.,2.])),[0.,-1.])
    def test_stationary(self):
        with self.assertRaises(ValueError):basis(np.zeros(2))
