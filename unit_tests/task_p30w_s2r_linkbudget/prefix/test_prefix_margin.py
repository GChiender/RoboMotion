from s2r_linkbudget.prefix_margin import interval
import unittest
import numpy as np
class BoundaryTest(unittest.TestCase):
    def test_p7_half_open(self):
        self.assertEqual(interval(np.array([0,8,10,11]),np.array([13]),3,8),(3,5))
    def test_p8_repeated(self):
        self.assertEqual(interval(np.array([0,8,10,11]),np.array([13]),3,8,np.array([[0],[1],[1],[2]])),(2,5))
    def test_p9_no_context(self):
        with self.assertRaises(ValueError):interval(np.array([8,10,11]),np.array([11]),3,8)
