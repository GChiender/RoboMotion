import unittest
import numpy as np
from s2r_pivot.compare import match,impulse

class Accounting(unittest.TestCase):
    def test_current_only(self):
        np.testing.assert_array_equal(match(np.array([20,40,60]),np.array([20,32,40]),15),[0,0,1])
        for t in ([19],[36],[80]):
            with self.assertRaises(ValueError):match(np.array([20,40,60]),np.array(t),15)

    def test_slip(self):
        e=impulse(np.array([[2.,3.,8.],[8.,-2.,2.]]))
        self.assertAlmostEqual(e['vertical'],.005)
        self.assertAlmostEqual(e['moment'],.0005)
        self.assertAlmostEqual(e['slip'],1.)
        self.assertIsNone(impulse(np.zeros((3,3)))['slip'])
