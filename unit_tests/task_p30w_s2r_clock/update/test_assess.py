import unittest
import numpy as np
from s2r_clock import assess as a


class Compare(unittest.TestCase):
    def test_edges(self):
        A=np.array([[1,1],[3,0],[9,1]])
        B=np.array([[2,1],[4,0],[6,1]])
        self.assertEqual(a.transition(A,B).tolist(),[1,1,-3])
    def test_missing(self):
        with self.assertRaises(ValueError):a.transition(np.array([[1,1]]),np.array([[1,0]]))
    def test_subsequence(self):
        self.assertEqual(a.fixed_frames(np.array([0,20,40,60]),np.array([15,55])),(1,3))
        with self.assertRaises(ValueError):a.fixed_frames(np.array([0,20,40,60]),np.array([15,19]))
    def test_timestamp(self):
        self.assertEqual(list(a.targets(np.array([15,17,22,34]),np.array([20,35]))),[1,3])
        with self.assertRaises(ValueError):a.targets(np.array([15,17,22,34]),np.array([12,35]))
