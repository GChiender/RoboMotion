import unittest
import numpy as np
from s2r_visibility.stamp_pairs import valid, room, phase_failures, nearest
from s2r_visibility.stamp import MS
class TestPairs(unittest.TestCase):
    def test_clock_boundary(self):
        self.assertEqual(valid(np.array([-10*MS,10*MS,10*MS-4]),np.array([1,0,4])).tolist(),[False,True,True])
    def test_reserve(self):
        self.assertEqual(room(np.array([0,100*MS]),np.array([130,230])*MS,0).tolist(),[0])
        self.assertEqual(room(np.array([0,100*MS]),np.array([130,230])*MS,1).tolist(),[-1])
    def test_expiry(self):
        self.assertEqual(phase_failures(np.array([250*MS]),np.array([250*MS]),0).tolist(),[0]+[1]*19)
    def test_order(self):
        with self.assertRaises(ValueError):room(np.array([0,1]),np.array([100,99]),0)
    def test_nearest(self):
        self.assertEqual(nearest(np.array([-2,0,4,6,11,17]),np.array([0,10])).tolist(),[0,0,0,1,1,1])
    def test_empty(self):
        with self.assertRaises(ValueError):nearest(np.array([0]),np.array([]))
