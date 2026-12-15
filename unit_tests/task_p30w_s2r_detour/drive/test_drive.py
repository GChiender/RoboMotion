import unittest
import numpy as np
from s2r_detour.drive_fit import fit, response, delayed, previous

class TestDrive(unittest.TestCase):
    def test_inertia(self):
        t=np.arange(1000)*2_000_000
        u=np.random.default_rng(9).normal(size=(1000,4))
        y=np.zeros_like(u)
        for n in range(1,len(t)): y[n]=response(y[n-1],u[n],.9,3.,2.)
        f=fit([(t,u,y)])
        self.assertEqual(f['tau_ms'],3.)
        self.assertAlmostEqual(f['gain'],.9)
        self.assertLess(f['rmse'],1e-12)
    def test_instant(self):
        u=np.arange(80.).reshape(20,4)
        f=fit([(np.arange(20)*2_000_000,u,u)])
        self.assertEqual(f['tau_ms'],0)
        self.assertAlmostEqual(f['gain'],1.)
    def test_disallow_constant_zero(self):
        x=np.zeros((10,4))
        with self.assertRaises(ValueError):fit([(np.arange(10)*2_000_000,x,x)])
    def test_large_gap(self):
        x=np.ones((10,4))
        with self.assertRaises(ValueError):fit([(np.arange(10)*5_000_000,x,x)])
    def test_prior(self):
        np.testing.assert_array_equal(previous(np.array([0,2,5]),np.array([0,1,2,4,5])),[0,0,1,1,2])
        with self.assertRaises(ValueError):previous(np.array([0,2]),np.array([-1]))
    def test_per_axis(self):
        t=np.array([0,2,4])*500_000
        np.testing.assert_array_equal(delayed(t,np.array([2,4])*500_000,np.array([0,1])),[[1,0],[2,1]])
    def test_pole(self):
        x=response(-.5,1.,1.2,1.,2.)
        y=-.5
        for i in range(4):y=response(y,1.,1.2,1.,.5)
        self.assertAlmostEqual(x,y)
    def test_monotone(self):
        with self.assertRaises(ValueError):previous(np.array([0,0,1]),np.array([1]))

class TestImpulse(unittest.TestCase):
    def test_balance(self):
        from s2r_detour.drive_balance import momentum
        z=np.zeros((2,16));v=z.copy()
        z[1,:4]=np.pi*.5
        v[:,4:]=1
        gyro=np.array([[1.,2.,4.]]*2)
        mom=momentum(z,v,gyro,np.zeros(4),2.,3.)
        np.testing.assert_allclose(mom,[[13.]*4,[17.]*4])
    def test_clock(self):
        from s2r_detour.drive_balance import window
        t=np.arange(-3,50,2)*1_000_000
        avg=window(t,np.stack([t,t],axis=1),0,40)
        np.testing.assert_allclose(avg,[20e6,20e6])
        with self.assertRaises(ValueError):window(t,np.ones((len(t),1)),0,70)

class TestFriction(unittest.TestCase):
    def test_sign(self):
        from s2r_detour.drive_balance import contact_bounds
        self.assertEqual(contact_bounds(-2.,-.7,-.1),(-3.5,-2.))
        self.assertEqual(contact_bounds(-2., .1, .7),(-2.,-.5))
    def test_mixed(self):
        from s2r_detour.drive_balance import contact_bounds
        self.assertEqual(contact_bounds(-2.,-.7,.1),(-3.5,-.5))
        self.assertEqual(contact_bounds(-2.,-.7,-.01),(-3.5,-.5))
