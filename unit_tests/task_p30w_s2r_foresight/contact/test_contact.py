import unittest
import numpy as np
from s2r_foresight import contact_math as c

class ContactTest(unittest.TestCase):
    def test_regimes(self):
        f=np.zeros((2,40,4))
        f[:, :, 0]=11
        f[0,1,0]=0
        f[0,7,1]=11
        f[1,:,1]=10
        z=np.zeros_like(f)
        z[0,:,1]=.002
        z[:,:,2]=.002
        z[0,1,2]=.001
        z[:,:,3]=.001
        np.testing.assert_array_equal(c.regimes(f,z),[[0,0,0,0],[1,0,-1,0]])
    def test_bad_bins(self):
        for value in (np.nan,-.1,np.inf):
            f=np.ones((1,40,4));f[0,0,0]=value
            with self.assertRaises(ValueError):c.regimes(f,f)
        with self.assertRaises(ValueError):c.regimes(f[:,:39],f[:,:39])
    def test_project(self):
        axis=np.array([[0.,1.],[1.,0.],[0.,.6]])
        v=np.array([[3.,-4.],[-4.,-3.],[3.,-4.]])
        part=c.project(axis,v)
        np.testing.assert_allclose(part,[[3,-4]]*3)
        np.testing.assert_allclose((v*v).sum(1),(part*part).sum(1))
    def test_vertical(self):
        with self.assertRaises(ValueError):c.project(np.zeros((3,2)),np.ones((3,2)))
    def test_rim(self):
        ax=np.array([0.,-.6,.6,.8])
        z=np.array([.108,.0999,.0999,.0828])
        np.testing.assert_allclose(c.rim(z,ax,.108),0,atol=1e-12)
        gap=np.array([.001,-.001,.001,-.001])
        delta=c.correction(gap,ax)
        np.testing.assert_allclose(c.rim(z+gap,ax,.108+delta),0,atol=1e-12)
