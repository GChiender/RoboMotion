import unittest
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from s2r_reserve.cam_math import mount, ray, estimate, delta, crossres, rolling
class TestOptic(unittest.TestCase):
    def setUp(self):
        x,y=np.meshgrid(np.linspace(90.,560.,12),np.linspace(40.,310.,7))
        self.xy=np.c_[x.ravel(),y.ravel()]
        self.u=self.xy-[319.5,179.5]
        rays=np.c_[self.u,np.full(len(self.u),405.)]
        self.a=rays/np.linalg.norm(rays,axis=1)[:,None]
        self.w=np.array([.008,-.012,.127])
    def test_front(self):
        np.testing.assert_allclose(mount('video2',[0.,0.,0.])@np.array([1.,2.,3.]),[-2.,-3.,1.])
    def test_rear(self):
        np.testing.assert_allclose(mount('video0',[0.,0.,0.])@np.array([1.,2.,3.]),[2.,-3.,-1.])
    def test_invalid(self):
        with self.assertRaises(ValueError):mount('foo',[0,0,0])
    def test_intrinsic(self):
        np.testing.assert_allclose(ray(self.xy,405.,0.),self.a)
    def test_distort(self):
        r=ray(np.array([[519.5,179.5]]),400.,-.2)
        self.assertAlmostEqual(r[0,0]/r[0,2],.5/.95)
    def test_rotation(self):
        for name in ('video0','video2'):
            m=mount(name,[4.,-6.,1.])
            q=Rot.from_rotvec(-m@self.w).apply(self.a)
            np.testing.assert_allclose(estimate(self.a,q,m),self.w,atol=1e-8)
    def test_outliers(self):
        m=mount('video0',[0.,0.,0.])
        q=Rot.from_rotvec(-m@self.w).apply(self.a)
        q[:4]=q[30:34]
        np.testing.assert_allclose(estimate(self.a,q,m),self.w,atol=1e-3)
    def test_singular(self):
        with self.assertRaises(ValueError):estimate(np.zeros((8,3)),np.zeros((8,3)),np.eye(3))
    def test_cayley(self):
        q=Rot.from_rotvec(-self.w).apply(self.a)
        np.testing.assert_allclose(crossres(self.a,q,np.tile(self.w,(len(q),1))),0.,atol=1e-10)
    def test_rolling(self):
        np.testing.assert_allclose(rolling(np.array([0.,179.5,359.]),11.,8.),[7.,11.,15.])
    def test_clock(self):
        t=np.arange(40)*5.
        w=np.c_[t/1000,np.ones(len(t)),-t/1000]
        np.testing.assert_allclose(delta(t,w,np.array([10.]),np.array([110.]))[0],[.006,.1,-.006])
    def test_range(self):
        with self.assertRaises(ValueError):delta(np.arange(40)*5.,np.ones((40,3)),np.array([12.]),np.array([200.]))
    def test_gap(self):
        with self.assertRaises(ValueError):delta(np.arange(40)*7.,np.ones((40,3)),np.array([12.]),np.array([200.]))
