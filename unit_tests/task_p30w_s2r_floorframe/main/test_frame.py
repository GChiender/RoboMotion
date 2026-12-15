import unittest
import numpy as np
from s2r_floorframe.frame import Frame,G
from s2r_wheelphase.fusion import increment
from s2r_rgb.contact_static import fit_rot
class Axes(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(25,dtype='i8')*5000000
        self.b=np.array([.01,-.008]);self.w=np.array([-.008,.003])
        self.f=Frame(self.b,self.w)
        rot=lambda v:fit_rot(np.eye(3)[2],np.r_[v,np.sqrt(1-v@v)])[0]
        self.B=rot(self.b);self.W=rot(self.w).T
        self.m=np.zeros((25,10))
        self.m[:,[0,1,2,3,4,5,8,9]]=[2.,3.,9.,.12,-.2,.9,.6,.8]
    def test_gravity(self):np.testing.assert_allclose(self.f.g,self.W@G,atol=1e-15)
    def test_acceleration(self):
        c=self.f.sensor(self.m)
        np.testing.assert_allclose(c[:,:3],self.m[:,:3]@self.B.T,atol=1e-12)
        np.testing.assert_allclose(c[:,3:6],self.m[:,3:6]@self.B.T,atol=1e-12)
        np.testing.assert_allclose(self.f.delta(self.t,c),increment(self.t,self.m)@self.W.T,atol=1e-13)
    def test_at_rest(self):
        m=self.m*0
        m[:,9]=1.;m[:,2]=9.81
        obs=self.f.sensor(m)
        np.testing.assert_allclose(self.f.delta(self.t,obs),0.,atol=1e-14)
    def test_order(self):
        import mujoco as mj
        q=self.f.sensor(self.m)[0]
        R=np.zeros(9);mj.mju_quat2Mat(R,q[[9,6,7,8]])
        np.testing.assert_allclose(R.reshape(3,3),self.W@np.array([[.28,-.96,0.],[.96,.28,0.],[0.,0.,1.]])@self.B.T,atol=1e-14)
    def test_back(self):
        m=self.f.sensor(self.m)
        x=np.zeros((25,42))
        x[:,3:7]=m[:,[9,6,7,8]]
        x[:,7:10]=m[:,3:6]
        x[:,:3]=[1.,2.,3.]
        x[:,10:]=3.
        z=self.f.restore(x)
        np.testing.assert_allclose(z[:,3:7],self.m[:,[9,6,7,8]],atol=1e-14)
        np.testing.assert_allclose(z[:,7:10],self.m[:,3:6],atol=1e-14)
        np.testing.assert_allclose(z[:,:3],x[:,:3]@self.W,atol=1e-14)
        np.testing.assert_array_equal(z[:,10:],x[:,10:])
    def test_invalid(self):
        for x in [np.array([.09,.0]),np.array([.01,np.nan]),np.ones(3)]:
            with self.assertRaises(ValueError):Frame(x,self.w)
    def test_invalid_clock(self):
        with self.assertRaises(ValueError):self.f.delta(self.t[::-1],self.m)
    def test_identity(self):
        f=Frame(self.b*0,self.w*0)
        np.testing.assert_array_equal(f.sensor(self.m),self.m)
        np.testing.assert_array_equal(f.delta(self.t,self.m),increment(self.t,self.m))
