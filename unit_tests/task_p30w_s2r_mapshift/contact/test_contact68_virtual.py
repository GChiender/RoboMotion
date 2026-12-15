import numpy as np
from unittest import TestCase
from s2r_mapshift.contact_virtual import observe, nearest

class Virtual(TestCase):
    def test_orientation(self):
        t=np.zeros((9,42));t[:,3]=1.
        t[3,3:7]=[2**-.5,0,2**-.5,0]
        t[:,7]=.1
        a=np.zeros((9,3));a[:,2]=2.
        z=observe(t,a)
        np.testing.assert_allclose(z[0,:3],[0,0,11.81])
        np.testing.assert_allclose(z[3,:3],[-11.81,0,0],atol=1e-12)
        np.testing.assert_allclose(z[3,3:6],[.1,0,0])
        np.testing.assert_allclose(z[3,6:],[0,2**-.5,0,2**-.5])
    def test_no_pose(self):
        with self.assertRaises(ValueError):observe(np.zeros((9,42)),np.zeros((9,3)))
    def test_rounding(self):
        self.assertEqual(nearest(np.array([.0021,.0039])),(36,True))
    def test_outside(self):
        self.assertEqual(nearest(np.array([-.001,.03])),(15,False))
