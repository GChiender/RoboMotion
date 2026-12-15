import unittest
import numpy as np
from s2r_continuum.yawcam_depth import depths,predict,multi

def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
class Depth(unittest.TestCase):
    def setUp(self):
        x,y=np.meshgrid(np.linspace(-.65,.65,8),np.linspace(-.4,.4,6))
        self.a=unit(np.stack([x.ravel(),y.ravel(),np.ones(48)],1))
        self.c=np.arange(48)
        self.rho=np.random.default_rng(79).uniform(.3,1.7,len(self.a))
        self.t=np.array([[.02,.01,0],[.01,-.01,0],[.025,-.02,.008]])
        self.b=unit(self.a[None]+self.rho[None,:,None]*self.t[:,None,:])

    def test_unknown_depth(self):
        np.testing.assert_allclose(depths(self.a,self.b[:2],self.t[:2]),self.rho,atol=1e-7)

    def test_nonnegative(self):
        np.testing.assert_allclose(depths(self.a,self.b[:2],-self.t[:2]),np.zeros(48))

    def test_scale(self):
        np.testing.assert_allclose(depths(self.a,self.b[:2],.5*self.t[:2]),2*self.rho,atol=1e-7)

    def test_prediction(self):
        np.testing.assert_allclose(predict(self.a,self.b[:2],self.t),self.b[2],atol=1e-7)

    def test_no_future(self):
        with self.assertRaises(ValueError):predict(self.a,self.b,self.t)

    def test_multiframe(self):
        self.assertLess(multi(self.a,self.b,self.c)[0],.0001)

    def test_still(self):
        no_motion=np.repeat(self.a[None],3,axis=0)
        self.assertLess(multi(self.a,no_motion,self.c)[0],.00001)

    def test_holdout(self):
        b=self.b.copy()
        ix=(self.c%8+self.c//8)%2==1
        b[2,ix]=unit(b[2,ix]+np.array([-.12,0,0]))
        self.assertGreater(multi(self.a,b,self.c)[0],1)

    def test_no_baseline(self):
        q=np.zeros_like(self.t)
        np.testing.assert_allclose(depths(self.a,self.b[:2],q[:2]),np.zeros(48))

    def test_no_diversity(self):
        with self.assertRaises(ValueError):multi(self.a,self.b,np.zeros(48,int))
