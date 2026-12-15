import numpy as np
import unittest
from s2r_sameworld.dynamics import W,R,tangent
class Tread(unittest.TestCase):
    def test_tilt(self):
        r,w=tangent([.6,-.6],.01)
        np.testing.assert_allclose(r,[.106,.106],atol=1e-15,rtol=0)
        np.testing.assert_allclose(w,[.0185,.0185],atol=1e-15,rtol=0)
    def test_level(self):
        r,w=tangent([0],W/2)
        self.assertEqual((r[0],w[0]),(R,W/2))
    def test_unmodified(self):
        r,w=tangent([0,.22,-.7],0)
        self.assertTrue(np.all(r==R) and np.all(w==W))
    def test_independent_arc(self):
        theta=np.linspace(0,np.pi/2,100001)
        for z in (0.,-.08,.3,-.38,.82):
            a,b=abs(z),np.sqrt(1-z*z)
            for c in (W/4,W/2,W*.75):
                shape=(R-c+c*np.cos(theta))*b+(W-c+c*np.sin(theta))*a
                r,w=tangent([z],c)
                self.assertAlmostEqual(float(np.max(shape)),r[0]*b+w[0]*a,places=10)
    def test_reject(self):
        for z,c in [([np.nan],0),([np.inf],0),([.2],W),([0],-.01),([0],np.nan),([1],0),([],0),([[.3]],.01)]:
            with self.assertRaises(ValueError):tangent(z,c)
