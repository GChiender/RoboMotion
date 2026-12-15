import unittest
import numpy as np
from s2r_hipphase.gait_math import grid
class Board(unittest.TestCase):
    def test_last_value(self):
        np.testing.assert_array_equal(grid([0,2,4],[1,2,3],[1,2,3],2),[1,2,2])
    def test_motion_reversal(self):
        with self.assertRaises(ValueError):grid([0,2,1,3],[1,2,3,4],[1,2],2)
    def test_gap(self):
        with self.assertRaises(ValueError):grid([0,1,6],[0,1,2],[1,6],4)
    def test_start(self):
        with self.assertRaises(ValueError):grid([1,2],[2,3],[0],2)
    def test_overrun(self):
        with self.assertRaises(ValueError):grid([1,2],[2,3],[6],2)
    def test_wrap(self):
        t=np.array([0,2,4],dtype='int64')+1_790_000_000_000_000_000
        np.testing.assert_array_equal(grid(t,[0,1,2],[t[0]+1,t[1],t[1]+1],2),[0,1,1])
    def test_nan(self):
        with self.assertRaises(ValueError):grid([1,2],[1,np.nan],[2],2)
    def test_unused_gap(self):
        np.testing.assert_array_equal(grid([0,5,6,7],[0,1,2,3],[6,7],2),[2,3])
