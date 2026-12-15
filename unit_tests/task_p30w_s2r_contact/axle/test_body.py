import unittest
import numpy as np
from s2r_contact import body as b


class Body(unittest.TestCase):
    def test_velocity(self):
        v=np.array([[1.,0.,-.1],[2.,0.,0.],[0.,1.,.1],[0.,3.,8.]])
        h=np.array([.01,.02,.02,.2])
        np.testing.assert_allclose(b.velocity(v,h),[-1.,-1./3,0.],atol=1e-10)
        with self.assertRaises(ValueError):b.velocity(v,np.full(4,np.nan))
    def test_guard(self):
        t=np.array([0,1,2,3],np.int64)*1000000
        x={'tu':t,'hu':t+200000,'hs':t,'t':t}
        self.assertEqual(b.imu_index(x,3),2)
        with self.assertRaises(ValueError):b.imu_index(x,0)
    def test_inference(self):
        x=np.zeros((2,16))
        x[:,3]=1.
        y=np.zeros_like(x)
        y[:,2]=-2.
        y[:,3]=-1.
        z=b.relative(x,y,np.zeros_like(x),np.zeros_like(x))
        np.testing.assert_allclose(z[:,[2,3]],[[0.,-1.],[0.,-1.]])
