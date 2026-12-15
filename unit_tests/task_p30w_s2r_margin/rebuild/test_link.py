import unittest
import numpy as np
from s2r_margin.rebuild_link import positions


class TestLink(unittest.TestCase):
    def test_contiguous(self):
        self.assertEqual(positions(np.arange(8),np.arange(1,4)).tolist(),[1,2,3])

    def test_bad_splits(self):
        for query in ([],[0,2],[7,8],[3,3],[6,5]):
            with self.assertRaises(ValueError):positions(np.arange(8),np.asarray(query,dtype=np.int64))

    def test_mismatched(self):
        with self.assertRaises(ValueError):positions(np.array([2,5,6]),np.array([2,4]))
