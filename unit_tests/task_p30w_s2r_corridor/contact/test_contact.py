import numpy as np
import unittest
from s2r_corridor import contact as x

class Tests(unittest.TestCase):
    def test_phase(self):
        self.assertEqual(x.phase(0,19999999),39)
        self.assertEqual(x.phase(0,-1),-1)
        self.assertEqual(x.phase(0,20000000),40)
        with self.assertRaises(ValueError): x.phase(0,15999999)
    def test_high(self):
        np.testing.assert_array_equal(x.near(np.array([.0005,.0006,.015,.012,.002]),np.array([85,85,85,84,93]),np.array([85,85,85,85,84])),[0,1,0,0,0])
    def test_guard(self):
        q=np.ones((3,8))
        q[:,0]=[1,.5,.6]
        q[1,5]=1.11
        y={n:q for n in ('D1','CL2','CR1')}
        self.assertEqual(x.choose(y)[:2],(2,1))
        with self.assertRaises(ValueError):x.choose(dict(y,D2=q))
    def test_imu_mount(self):
        imu=np.arange(10,dtype=float)
        imu[6:]=[0,0,0,1]
        rot=np.array([[0.,-1,0],[1.,0,0],[0,0,1]])
        r=x.mount(imu,rot)
        np.testing.assert_allclose(r[3:6],[-4,3,5])
        np.testing.assert_allclose(r[6:],[0.,0.,-.5**.5,.5**.5])
        np.testing.assert_allclose(x.mount(r,rot.T),imu,atol=1e-10)
