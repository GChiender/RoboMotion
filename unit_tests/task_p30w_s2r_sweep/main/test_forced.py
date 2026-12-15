import unittest
import numpy as np
from s2r_sweep import forced as f

class Holds(unittest.TestCase):
    def test_prior_edge(self):
        src=np.arange(7,dtype=np.int64)*2_000_000
        q=np.array([4_000_000,5_999_999,6_000_000],dtype=np.int64)
        ix=f.indices(src,q,np.array([0,8]))
        np.testing.assert_array_equal(ix,[[2,0],[2,0],[3,1]])
    def test_gap_and_absent(self):
        for t in ([0,5_000_000],[1,3],[0,1,1]):
            with self.assertRaises(ValueError):
                f.indices(np.array(t),np.array([0,5_000_000]),np.array([0]))
    def test_named_axes(self):
        self.assertEqual(f.reorder(['b','a'],['a','b']),[1,0])
        for names in (['b','c'],['b','b'],['b']):
            with self.assertRaises(ValueError):f.reorder(names,['a','b'])
