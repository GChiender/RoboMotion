import unittest
import numpy as np
from s2r_clock import engine as e


class Association(unittest.TestCase):
    def test_no_warmup(self):
        ix=np.arange(316)
        np.testing.assert_array_equal(e.requests_for(ix,0,14),np.arange(300,314))
        np.testing.assert_array_equal(e.requests_for(ix,6,8),np.arange(306,314))
    def test_size(self):
        with self.assertRaises(ValueError):e.requests_for(np.arange(330),2,31)
