import unittest
import numpy as np
from s2r_floorframe.metrics import yaw,span
class Measured(unittest.TestCase):
    def test_wrap(self):
        a=np.deg2rad([178,179,181,182])*.5
        q=np.stack([a*0,a*0,np.sin(a),np.cos(a)],axis=1)
        q[-1]*=-1
        np.testing.assert_allclose(yaw(q),[0,1,3,4],atol=1.e-12)
    def test_bad(self):
        for q in [np.ones((4,4)),np.full((4,4),np.nan)]:
            with self.assertRaises(ValueError):yaw(q)
    def test_boundary(self):
        t=np.array([1,4,8,10,15,22],dtype='i8')*1000000
        h=np.array([2,2,34,35,37,39],dtype='i8')*1000000
        self.assertEqual(span(t,h,4000000,10000000,4),(4.,32.))
        with self.assertRaises(ValueError):span(t,h,4000000,11000000,4)
        with self.assertRaises(ValueError):span(t,h,0,10000000,4)
        with self.assertRaises(ValueError):span(t,h,4000000,3000000,4)
