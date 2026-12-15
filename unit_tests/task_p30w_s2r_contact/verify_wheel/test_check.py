import unittest
import numpy as np
from check import windows,commands
class Verification(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(windows(np.array([True]*20)),[])
        self.assertEqual(windows(np.array([True]*21)),[2])
        self.assertEqual(windows(np.array([True]*37)),[2,18])
    def test_edges(self):
        t=np.array([10,12,16,18])
        x=np.array([0.,1.,1.,2.])
        a,b,c=commands(t,x,2,np.array([14,17]),np.array([20,21]))
        np.testing.assert_array_equal(a,[1.,1.])
        np.testing.assert_array_equal(b,[1.,2.])
        np.testing.assert_array_equal(c,[6,3])
