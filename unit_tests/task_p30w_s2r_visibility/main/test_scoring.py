import unittest
import numpy as np
from s2r_visibility.scoring import stable_index

class Windows(unittest.TestCase):
    def test_length(self):
        z=np.zeros(32)
        self.assertIsNone(stable_index(z,z,2,26))
        self.assertEqual(stable_index(z,z,2,27),27)
    def test_endpoint(self):
        v=np.full(100,.01);w=np.full(100,.05)
        v[23]+=.000001
        w[40]+=.000001
        self.assertIsNone(stable_index(v,w,0,65))
        self.assertEqual(stable_index(v,w,0,66),66)
    def test_no_diversion(self):
        z=np.zeros(32);z[7]=np.nan
        self.assertIsNone(stable_index(z,z,1,32))
