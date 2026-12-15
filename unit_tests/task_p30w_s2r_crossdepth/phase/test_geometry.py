import unittest
import numpy as np
from s2r_crossdepth.phase_hub import rotations,interpolate,proxy

class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(4,dtype=np.int64)*2_000_000
        self.q=np.zeros((4,12))
        self.v=np.zeros((4,4))
        self.r=np.repeat(np.eye(3)[None],4,0)
    def test_P3_static(self):
        self.v[:]=1.
        for z in proxy(self.t,self.q,self.v,self.r).values():
            np.testing.assert_allclose(z,0.)
    def test_P3_one_wheel(self):
        self.v[:,0]=1.
        z=proxy(self.t,self.q,self.v,self.r)
        np.testing.assert_allclose(z['wheel'][-1],[.486,-.162,-.162,-.162])
        np.testing.assert_allclose(z['residual'],-z['wheel'])
    def test_P3_only_calf(self):
        self.q[1:,8]=np.pi/2
        z=proxy(self.t,self.q,self.v,self.r)
        np.testing.assert_allclose(z['leg'],z['calf'],atol=1e-10)
        np.testing.assert_allclose(z['thigh'],0.,atol=1e-10)
        self.assertLess(z['demand'][-1,0],0)
    def test_P3_world_heading(self):
        self.q[1:,8]=.12
        a=proxy(self.t,self.q,self.v,self.r)
        rz=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        b=proxy(self.t,self.q,self.v,rz@self.r)
        for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-11)
    def test_P3_antipodal(self):
        q=np.array([[1.,0,0,0],[-1.,0,0,0]])
        np.testing.assert_allclose(interpolate(self.t[[0,3]],q,self.t),self.r)
    def test_P3_overhang(self):
        with self.assertRaises(ValueError):
            interpolate(self.t[[0,2]],np.array([[1.,0,0,0],[1.,0,0,0]]),self.t)
        with self.assertRaises(ValueError):rotations(np.zeros((2,4)))
