import unittest
import numpy as np
from s2r_precision.attitude import estimate,region,rotate,floor_gravity

class TestReference(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,90,180,270,720,450])
        self.s=['C']*4+['D']*2
        self.z=np.array([[3,2],[1,0],[-1,2],[1,4],[1,5],[4,2]])
    def test_A1_two_floors(self):
        np.testing.assert_allclose(estimate(self.y,self.s,self.z),[1,2,2,0,0,3],atol=1e-12)
    def test_A2_yaw_reference(self):
        np.testing.assert_allclose(estimate(self.y+90,self.s,self.z),[1,2,0,2,-3,0],atol=1e-12)
    def test_A3_parallel(self):
        with self.assertRaises(ValueError):estimate([0]*6,self.s,self.z)
    def test_A4_weak(self):
        with self.assertRaises(ValueError):estimate(self.y/1e5,self.s,self.z)
    def test_A5_invalid(self):
        self.y=self.y.astype(float)
        self.y[0]=np.nan
        with self.assertRaises(ValueError):estimate(self.y,self.s,self.z)
    def test_A6_continuity(self):
        t=2_000_000*np.arange(200)
        self.assertEqual(region(t,2000000,202000000,4),slice(1,101))
        self.assertIsNone(region(np.delete(t,[3,4]),2000000,202000000,4))
        self.assertIsNone(region(t,2000000,410000000,4))
    def test_A7_rotation(self):
        Q=rotate([0,90])
        np.testing.assert_allclose(Q@[0,0,1],[1,0,0],atol=1e-12)
        np.testing.assert_allclose(Q.T@Q,np.eye(3),atol=1e-12)
    def test_A8_gravity(self):
        k=np.sqrt(.5)
        np.testing.assert_allclose(floor_gravity([k,0,k,0],[.6,0,-.8]),[.8,0,.6],atol=1e-12)
