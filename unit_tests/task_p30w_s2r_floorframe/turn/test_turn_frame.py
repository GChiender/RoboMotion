import unittest
import numpy as np
from s2r_floorframe.turn_math import G,frames,convert,recover,increment,angle,MS
from s2r_traction.speed import rotate
class Frame(unittest.TestCase):
    def setUp(self):
        self.i=np.tile([4.,-2.,7.,.1,-.3,.7,0.,0.,.6,.8],(25,1))
        self.B=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        self.W=np.array([[.8,0.,.6],[0.,1.,0.],[-.6,0.,.8]])
        self.x=np.zeros((25,42))
        self.x[:,[4,5,6,3]]=self.i[:,6:]
        self.x[:,7:10]=self.i[:,3:6]
        self.t=np.arange(25)*5*MS
    def test_joint_sign(self):
        b,w=frames([.01,.02,-.03,.04])
        np.testing.assert_allclose(b[:2,2],[.01,.02],atol=1e-14)
        np.testing.assert_allclose(w[2,:2],[-.03,.04],atol=1e-14)
        np.testing.assert_allclose(b@b.T,np.eye(3),atol=1.e-14)
        np.testing.assert_allclose(w@w.T,np.eye(3),atol=1.e-14)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):frames([np.nan,0.,0.,0.])
    def test_large(self):
        with self.assertRaises(ValueError):frames([0.,0.,1.,0.])
    def test_forward(self):
        m=convert(self.i,self.B,self.W)
        np.testing.assert_allclose(rotate(m[:,6:]),self.W@rotate(self.i[:,6:])@self.B.T,atol=1.e-13)
    def test_axes(self):
        m=convert(self.i,self.B,self.W)
        np.testing.assert_allclose(m[:,:3],self.i[:,:3]@self.B.T)
        np.testing.assert_allclose(m[:,3:6],self.i[:,3:6]@self.B.T)
    def test_inverse(self):
        y=recover(self.x,self.B,self.W)
        np.testing.assert_allclose(rotate(y[:,[4,5,6,3]]),self.W.T@rotate(self.i[:,6:])@self.B,atol=1.e-13)
        np.testing.assert_allclose(y[:,7:10],self.x[:,7:10]@self.B)
    def test_identity(self):
        m=convert(self.i,np.eye(3),np.eye(3))
        self.assertFalse(np.shares_memory(m,self.i))
        np.testing.assert_array_equal(m,self.i)
    def test_bad_quat(self):
        self.i[0,6:]=0
        with self.assertRaises(ValueError):convert(self.i,self.B,self.W)
    def test_bad_rotation(self):
        with self.assertRaises(ValueError):convert(self.i,-np.eye(3),self.W)
    def test_gravity(self):
        self.i[:,:3]=-G
        m=convert(self.i,self.B,self.W)
        np.testing.assert_allclose(increment(self.t,m,self.W@G),0.,atol=1.e-13)
    def test_constant(self):
        self.i[:,:3]=[0,0,10.81]
        m=convert(self.i,self.B,self.W)
        np.testing.assert_allclose(increment(self.t,m,self.W@G),np.outer((24-np.arange(25))*.005,self.W[:,2]),atol=1e-13)
    def test_gap(self):
        self.t[-1]+=6*MS
        with self.assertRaises(ValueError):increment(self.t,self.i,G)
    def test_wrap(self):
        np.testing.assert_allclose(angle(np.array([-179,179]),np.array([179,-179])),[2,-2])
