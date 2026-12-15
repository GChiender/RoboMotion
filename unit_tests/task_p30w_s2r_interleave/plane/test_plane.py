import unittest
import numpy as np
from s2r_interleave import plane as p

class Geometry(unittest.TestCase):
    def setUp(self):
        self.c=np.array([[1.,.5,0],[1,-.5,0],[-1,.5,0],[-1,-.5,0]])
        self.a=np.tile([0.,1.,0.],(4,1))

    def test_tilt(self):
        self.c[:,2]=self.c[:,:2]@[.04,-.02]
        n,h,v=p.solve(self.c,self.a)
        np.testing.assert_allclose(h,0.,atol=1e-12)
        np.testing.assert_allclose(n/n[2],[-.04,.02,1.],atol=1e-10)

    def test_edge(self):
        n=np.array([0.,.6,.8])
        h=p.surface(self.c,self.a,n)
        np.testing.assert_allclose(h,self.c@n-(.108*.8+.0225*.6))
        np.testing.assert_allclose(p.surface(self.c,self.a,n,0),self.c@n-.108*.8)

    def test_warp(self):
        self.c[:,2]+=.002*p.DIAG
        _,h,v=p.solve(self.c,self.a)
        self.assertAlmostEqual(h@v,.002,places=12)
        self.assertAlmostEqual(np.ptp(h),.004)

    def test_invalid(self):
        for a,n,w in [(self.a,[0.,0.,2.],1),(self.a*2,[0.,0.,1.],1),(self.a,[0.,0.,1.],2)]:
            with self.assertRaises(ValueError):p.surface(self.c,a,np.asarray(n),w)

    def test_degenerate(self):
        with self.assertRaises(ValueError):p.solve(self.c*0,self.a)

class Fit(unittest.TestCase):
    f=np.array([-50.,0.,50.])
    r=np.ones(3)
    def test_pressure(self):
        u,k=p.regress(1.5-self.f*.02,self.r,self.f)
        self.assertAlmostEqual(u,1.5)
        self.assertAlmostEqual(k,.02)

    def test_bound(self):
        self.assertAlmostEqual(p.regress(1.5+self.f*.02,self.r,self.f)[1],0)
        self.assertAlmostEqual(p.regress(1.5-self.f*.08,self.r,self.f)[1],.04)

    def test_na(self):
        with self.assertRaises(ValueError):p.regress(self.r,self.r,self.r)
        with self.assertRaises(ValueError):p.regress(self.f*np.nan,self.r,self.f)

    def test_anchor(self):
        turns=np.array([0.,90.,180.])
        q=np.array([[3.,3.],[2.,0.],[-1.,1.]])
        np.testing.assert_allclose(p.split(turns,q),[1.,2.,2.,1.],atol=1e-9)

    def test_weak(self):
        with self.assertRaises(ValueError):p.split(np.array([0.,.1]),np.ones((2,2)))

class Anchor(unittest.TestCase):
    def test_rotate_only_floor(self):
        np.testing.assert_allclose(p.transfer(np.array([1.,2.]),np.array([3.,3.]),0.,90.),[2.,0.],atol=1e-10)

    def test_same_turn(self):
        np.testing.assert_allclose(p.transfer(np.array([1.,2.]),np.array([3.,3.]),21.,381.),[3.,3.],atol=1e-10)

    def test_bad_heading(self):
        with self.assertRaises(ValueError):p.transfer(np.ones(2),np.ones(2),np.nan,90.)
