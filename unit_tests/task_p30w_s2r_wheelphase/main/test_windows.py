import unittest
import numpy as np
from s2r_wheelphase.longer import starts
class Windows(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(500,dtype=np.int64)*5000000
    def test_no_overlap(self):
        self.assertEqual(starts(self.t,122000000,1500000000),[25,145])
    def test_short(self):
        with self.assertRaises(ValueError):starts(self.t,123000000,425000000)
    def test_no_pre(self):
        with self.assertRaises(ValueError):starts(self.t,10000000,852000000)
    def test_inverted(self):
        with self.assertRaises(ValueError):starts(self.t[::-1],125000000,1000000000)
