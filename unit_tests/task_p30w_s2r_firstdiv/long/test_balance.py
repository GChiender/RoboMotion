import unittest
from types import SimpleNamespace
import numpy as np
from s2r_firstdiv.long_feedback import allocate,body,correction,delayed,selected

class Laws(unittest.TestCase):
    def setUp(self):
        self.J=np.tile(np.eye(4),(1,3))
        self.A=np.array([[1.,1.,1.,1.],[1.,-1.,1.,-1.],[-1.,-1.,1.,1.]])
        self.M=np.linalg.pinv(self.A)[:,1:]
        self.up=np.array([0.,0.,1.])
        self.z=np.zeros(3)
        self.spec=SimpleNamespace(M=self.M,J=self.J,u=self.up,kp=10.,kd=5.,cap=2.,
                       scale=1.,h=.5,r=.1,wheel_cap=3.)
        self.pitch=np.array([-.1,0.,np.sqrt(.99)])
        self.roll=np.array([0.,.1,np.sqrt(.99)])
    def test_balance(self):
        forces=allocate(self.M,[2.,-1.],2.)
        np.testing.assert_allclose(self.A@forces,[0.,2.,-1.],atol=1e-14)
    def test_bound(self):
        forces=allocate(self.M,[24.,-8.],2.)
        self.assertAlmostEqual(max(abs(forces)),2.)
        np.testing.assert_allclose(self.A@forces,[0.,6.,-2.],atol=1e-14)
    def test_attitude(self):
        q=np.array([.8,0.,.6,0.])
        np.testing.assert_allclose(body(q,self.up),[-.96,0.,.28])
    def test_roll(self):
        x,f=correction(self.spec,self.roll,self.z,'legs')
        np.testing.assert_allclose(self.A@f,[0.,-1.,0.],atol=1e-14)
        np.testing.assert_allclose(x[:12],-self.J.T@f,atol=1e-14)
    def test_pitch(self):
        x,f=correction(self.spec,self.pitch,self.z,'joint')
        np.testing.assert_allclose(self.A@f,[0.,0.,-1.],atol=1e-14)
        np.testing.assert_allclose(x[12:],1.,atol=1e-14)
    def test_damping(self):
        x,f=correction(self.spec,self.up,np.array([.2,-.6,10.]),'rate')
        np.testing.assert_allclose(self.A@f,[0.,-1.,3.],atol=1e-14)
    def test_yaw_removed(self):
        x,f=correction(self.spec,self.pitch,3*self.pitch,'joint')
        np.testing.assert_allclose(self.A@f,[0.,0.,-1.],atol=1e-14)
        np.testing.assert_allclose(x[12:],1.)
    def test_mask_roll(self):
        x,f=correction(self.spec,self.roll,np.array([0.,.2,0.]),'roll')
        np.testing.assert_allclose(self.A@f,[0.,-1.,0.],atol=1e-14)
    def test_mask_pitch(self):
        x,f=correction(self.spec,self.pitch,np.array([.2,0.,0.]),'pitch')
        np.testing.assert_allclose(self.A@f,[0.,0.,-1.],atol=1e-14)
    def test_position(self):
        _,f=correction(self.spec,self.pitch,np.array([0.,-.2,0.]),'angle')
        np.testing.assert_allclose(self.A@f,[0.,0.,-1.],atol=1e-14)
    def test_wheel(self):
        x,f=correction(self.spec,self.up,np.array([1.,-2.,0.]),'wheel')
        np.testing.assert_allclose(x[:12],0.)
        np.testing.assert_allclose(x[12:],-3.)
    def test_bad(self):
        with self.assertRaises(ValueError):correction(self.spec,self.up,self.z,'real')
    def test_hip_delay(self):
        out=np.zeros((80,16))
        delayed(out,20,np.ones(16))
        np.testing.assert_array_equal(np.flatnonzero(out[:,0]),np.arange(28,48))
        np.testing.assert_array_equal(np.flatnonzero(out[:,15]),np.arange(20,40))
    def test_partial(self):
        out=np.zeros((22,16))
        delayed(out,20,np.ones(16))
        self.assertEqual(out.sum(),24.)
    def test_early_stop(self):
        self.assertEqual(selected('first480',959),'joint')
        self.assertEqual(selected('first480',960),'off')
    def test_late_stop(self):
        self.assertEqual(selected('first2s',3999),'joint')
        self.assertEqual(selected('first2s',4000),'off')
    def test_late_start(self):
        self.assertEqual(selected('after2s',3999),'off')
        self.assertEqual(selected('after2s',4000),'joint')
