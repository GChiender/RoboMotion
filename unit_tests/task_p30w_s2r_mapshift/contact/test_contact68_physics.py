import unittest as u
import numpy as np
from s2r_mapshift.contact import backward, fit, choose, windows

class Kinematics(u.TestCase):
    def setUp(self):
        self.ts=2345678900123456789+np.array([-20,-16,-11,-6,0],dtype=np.int64)*1000000
    def test_irregular(self):
        z,v=backward(self.ts,np.full(5,4.))
        t=(self.ts-self.ts[-1])*1e-9
        np.testing.assert_allclose(z,2*t*t,atol=1e-14)
        np.testing.assert_allclose(v,4*t,atol=1e-14)
    def test_jerk(self):
        t=(self.ts-self.ts[-1])*1e-9
        z,v=backward(self.ts,3+6*t)
        np.testing.assert_allclose(z,1.5*t*t+t**3,atol=1e-14)
        np.testing.assert_allclose(v,3*t+3*t*t,atol=1e-14)
    def test_endpoints(self):
        t=(self.ts-self.ts[-1])*1e-9
        h=.6+.3*t+2*t*t
        z,v=fit(self.ts,np.full(5,4.),h,np.array([[0.,0.],[.002,.004]]))
        np.testing.assert_allclose(z[0],h,atol=1e-14)
        np.testing.assert_allclose(v[0],.3+4*t,atol=1e-14)
        np.testing.assert_allclose(v[1],.2+4*t,atol=1e-14)
        np.testing.assert_allclose(z[1,[0,-1]],h[[0,-1]]-[.002,.004],atol=1e-14)
    def test_clock(self):
        for t in (self.ts[::-1],self.ts[:0],self.ts.astype(float),self.ts[[0,4]]):
            with self.assertRaises(ValueError):backward(t,np.zeros(len(t)))
    def test_bad_signal(self):
        with self.assertRaises(ValueError):backward(self.ts,np.full(5,np.nan))
    def test_impulse(self):
        self.assertEqual(choose(np.array([[1.,3.],[2.,2.],[3.,1.]]),np.array([2.,2.]))[0],1)
    def test_first(self):
        self.assertEqual(choose(np.zeros((3,2)),np.zeros(2))[0],0)
    def test_impulse_bad(self):
        for x in (np.empty((0,2)),np.ones((2,3)),np.full((5,2),np.nan)):
            with self.assertRaises(ValueError):choose(x,np.ones(2))
    def test_windows(self):
        t=100000000+np.arange(9,dtype=np.int64)*5000000
        p=windows(t)
        self.assertEqual(p.shape,(2,9))
        np.testing.assert_allclose(p@np.arange(9),[.04,.12])
        np.testing.assert_allclose(p.sum(1),[.020,.020])
