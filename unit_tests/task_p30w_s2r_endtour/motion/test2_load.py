import unittest
import numpy as np
from s2r_endtour.motion import projection,invert

class Cone(unittest.TestCase):
    def setUp(self):
        self.f=np.array([[1.,2.,10.],[3.,4.,0.],[0.,0.,-1.],[1.,0.,2.]])
        self.j=np.eye(12,22,k=6).reshape(4,3,22)
        self.b=np.r_[np.zeros(6),self.f.ravel(),np.zeros(4)]

    def test_analytic(self):
        ans=projection(self.f,.5)
        # dot([5,0],[.5,1])/1.25 = 2; tangent magnitude 1.
        np.testing.assert_allclose(ans,[[1,2,10],[.6,.8,2],[0,0,0],[1,0,2]])
        np.testing.assert_allclose(projection(ans,.5),ans)
        self.assertEqual(self.f[1,0],3)

    def test_known_solution(self):
        exact=projection(self.f,.5)
        b=self.b.copy();b[6:18]=exact.ravel()
        np.testing.assert_allclose(invert(self.j,b,.5),exact,atol=1e-8)

    def test_unphysical(self):
        f=invert(self.j,self.b,.5)
        np.testing.assert_allclose(f[1],[.6,.8,2],atol=1e-8)
        self.assertTrue(np.all(np.linalg.norm(f[:,:2],axis=1)<=.5*f[:,2]+1e-8))

    def test_malformed(self):
        for mu in [0.,-.05,float('nan')]:
            with self.assertRaises(ValueError):projection(self.f,mu)
        with self.assertRaises(ValueError):invert(self.j*0,self.b,.5)
        with self.assertRaises(ValueError):invert(self.j.transpose(1,0,2),self.b,.5)
        self.f[0,1]=np.nan
        with self.assertRaises(ValueError):projection(self.f,.7)
