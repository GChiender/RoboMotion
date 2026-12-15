import numpy as np
import unittest
from s2r_traction import axle


class Torque(unittest.TestCase):
    def test_constant(self):
        u=np.ones((4,1));z=u*0
        # Constant 1 rad/s, driving velocity command 3, drag .05, friction .45.
        lo,hi= axleresult=axle.balance(u,z,u[:-1]*3.,u[:-1]*.002)
        np.testing.assert_allclose(lo,[-5.5])
        np.testing.assert_allclose(hi,lo)
    def test_accelerate(self):
        v=np.arange(1.,5.)[:,None]
        u=(v[1:]+v[:-1])/2.
        lo,hi=axle.balance(v,v,u,np.full((3,1),.01))
        self.assertAlmostEqual(float(lo[0]),(.0089754*2+.015)*100+.05*2.5+.45)
    def test_stopped(self):
        v=np.zeros((3,1))
        a,b=axle.balance(v,v,v[:-1],np.full((2,1),.01))
        self.assertAlmostEqual(a[0],-.45)
        self.assertAlmostEqual(b[0],.45)
    def test_change(self):
        t=np.array([12,14,16,18])
        edges=np.array([0,11,14])
        np.testing.assert_array_equal(axle.average(t,edges,np.array([0.,2.,4.]),2),[1.,2.,4.])
