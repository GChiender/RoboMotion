import unittest
import numpy as np
from s2r_continuum.yawcam import residuals

def unit(x):
    return x/np.linalg.norm(x,axis=1)[:,None]

class Geometry(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[0.,0.,1.],[0.,0.,1.]])
        self.b=unit(np.array([[.1,0.,1.],[-.1,0.,1.]]))

    def test_negative_depth_rejected(self):
        got=residuals(self.a,self.b,np.array([[1.,0.,0.]]))
        np.testing.assert_allclose(got,[[0,np.degrees(np.arctan(.1))]],atol=2e-6)

    def test_still(self):
        np.testing.assert_allclose(residuals(self.a,self.a,np.eye(3)),np.zeros((3,2)),atol=2e-6)

    def test_axis(self):
        np.testing.assert_allclose(residuals(self.a,self.b,np.array([[0.,0.,-1.],[0.,0.,1.]])),np.degrees(np.arctan(.1)),atol=2e-6)

    def test_wrong_plane(self):
        got=residuals(self.a,self.b,np.array([[0.,1.,0.]]))
        np.testing.assert_allclose(got,np.degrees(np.arctan(.1)),atol=2e-6)

    def test_zero(self):
        with self.assertRaises(ValueError):residuals(self.a,self.b,np.zeros((1,3)))
