import unittest
import numpy as np
from s2r_margin import gravity as g

class Frames(unittest.TestCase):
    def test_turn(self):
        t=np.arange(8,dtype=np.int64)*5000000+1797070583231504157
        a=np.arange(8)*.001
        q=np.c_[np.cos(a),a*0,a*0,np.sin(a)]
        q[3:5]*=-1
        rate=g.derivative(t,q)
        np.testing.assert_allclose(rate,np.tile([0,0,.4],(7,1)),atol=1e-8)
    def test_bad_norm(self):
        with self.assertRaises(ValueError):g.derivative(np.arange(2),np.zeros((2,4)))
    def test_bad_time(self):
        with self.assertRaises(ValueError):g.derivative(np.array([2,1]),np.tile([1.,0.,0.,0.],(2,1)))
    def test_duplicate(self):
        with self.assertRaises(ValueError):g.derivative(np.array([1,1]),np.tile([1.,0.,0.,0.],(2,1)))
    def test_slope(self):
        self.assertAlmostEqual(g.normal(np.array([.1,.1,.1,.1]),np.array([0.,0.,.02,.03])), -.1)
    def test_height(self):
        a=np.array([.001,.002,.1,.1])
        b=np.array([0.,0.,.08,.08])
        self.assertTrue(-.0016<g.normal(a,b)<-.0014)
        self.assertAlmostEqual(g.normal(a,b),g.normal(a,b-.1))
    def test_missing(self):
        with self.assertRaises(ValueError):g.normal(np.ones(4),np.ones(3))
    def test_nan(self):
        with self.assertRaises(ValueError):g.normal(np.array([0,0,np.nan,0]),np.ones(4))
    def test_prefix(self):
        h={k+'_board_ns':np.array([1,2,3])for k in ['imu','target','state']}
        with self.assertRaises(ValueError):g.check(h,3)
        g.check(h,4)
    def test_mapping(self):
        q=np.array([.7,.1,.2,.32]);q/=np.linalg.norm(q)
        w=np.array([.13,.45,-.23])
        B,S=g.rotate([1,-5]),g.rotate([-4,2])
        v,x=g.mo(q,w,B,S,False)
        y,z=g.mo(v,x,B,S,True)
        np.testing.assert_allclose(y,q,atol=1e-12)
        np.testing.assert_allclose(z,w,atol=1e-12)
    def test_physical(self):
        B,S=g.rotate([1,-5]),g.rotate([-4,2])
        q,w=g.mo(np.array([1.,0.,0.,0.]),np.eye(3)[1],B,S,False)
        np.testing.assert_allclose(w,B[:,1])
        np.testing.assert_allclose(g.matrix(q),S.T@B.T,atol=1e-12)
    def test_grid(self):
        t=1797070583231504157+np.array([0,500000,1000000],dtype=np.int64)
        y=np.array([[0.,1.],[2.,2.],[0.,3.]])
        np.testing.assert_allclose(g.sample(t,y,t[:2]+250000),[[1,1.5],[1,2.5]])
    def test_support(self):
        with self.assertRaises(ValueError):g.sample(np.arange(3),np.ones((3,2)),np.array([-2,3]))


class Guard(unittest.TestCase):
    def test_prefix_clock(self):
        h={k+'_board_ns':np.array([1,2,2])for k in ['imu','target','state']}
        with self.assertRaises(ValueError):g.check(h,3)

    def test_angular_momentum(self):
        # A single moving sphere about its centre has no orbital term.
        m=g.mj.MjModel.from_xml_string('<mujoco><worldbody><body name="base_link"><freejoint/><geom type="sphere" size=".1" mass="5"/></body></worldbody></mujoco>')
        d=g.mj.MjData(m)
        d.qvel[:]=[2.,3.,1.,.4,.5,2.]
        g.mj.mj_forward(m,d)
        np.testing.assert_allclose(g.momentum(m,d,np.array([0.,0.,1.])),[.04,0.],atol=1.e-12)

    def test_orientation_difference(self):
        q=np.array([[.70710678118,.70710678118,0,0],[.5,.5,-.5,.5]])
        got=g.derivative(np.array([0,1_000_000_000]),q)
        np.testing.assert_allclose(got,[[0.,0.,np.pi/2]],atol=1.e-12)
