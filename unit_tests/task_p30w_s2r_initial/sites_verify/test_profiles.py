import unittest
import numpy as np
from profiles import prefix,signature,thin
class Starts(unittest.TestCase):
    def test_prefix(self):
        z=np.arange(8)[:,None];x=z.copy()
        x[3]+=1
        self.assertEqual(prefix(z,x),3)
        self.assertEqual(prefix(z,z[:5]),5)
        self.assertEqual(signature(z,3),signature(x,3))
        self.assertNotEqual(signature(z,4),signature(x,4))
    def test_keep_endpoints(self):
        xy=np.vstack([np.zeros((50,2)),np.ones((25,2)),np.zeros((3,2))])
        t=thin(xy)
        np.testing.assert_array_equal(t,[[0,0],[1,1],[0,0]])
