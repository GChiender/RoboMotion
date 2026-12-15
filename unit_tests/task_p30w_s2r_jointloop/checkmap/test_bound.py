import unittest
import numpy as np
import verify

class Independent(unittest.TestCase):
    def test_lipschitz(self):
        xy=np.array([[.7,.7],[.7,.8],[.7,.9]])
        s=dict(size=[2,2],boxes=[])
        low,hi=verify.bounds(xy,s)
        self.assertAlmostEqual(low,.65)
        self.assertAlmostEqual(hi,.7)

    def test_not_safe_from_endpoints(self):
        xy=np.array([[1.,3.],[5.,3.]])
        s=dict(size=[6,6],boxes=[[2.5,2.,3.5,4.,1.1]])
        low,hi=verify.bounds(xy,s)
        self.assertLessEqual(low,0.)
        self.assertGreater(hi,.67)
