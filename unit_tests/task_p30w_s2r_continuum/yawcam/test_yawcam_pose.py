import unittest
import numpy as np
from s2r_continuum.yawcam import delta,hypotheses,integral,cells_median

def rz(yaw):
    c,s=np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def rx(roll):
    return np.roll(np.roll(rz(roll),1,axis=0),1,axis=1)

class Pose(unittest.TestCase):
    def test_cross(self):
        self.assertAlmostEqual(delta(rz(177),rz(-170)),13)
        self.assertAlmostEqual(delta(rz(-177),rz(170)),-13)
    def test_rotation_sign(self):
        r=hypotheses(rz(70),rz(73),rz(-50),rz(-55))
        np.testing.assert_allclose(np.array([[1.,0.,0.]])@r['real'],np.array([[np.cos(np.radians(3)),-np.sin(np.radians(3)),0.]]),atol=1e-9)
    def test_simulated_heading_preserves_real_tilt(self):
        a=rz(-34)@rx(6)
        b=rz(-28)@rx(2)
        z=hypotheses(a,b,rz(40)@rx(5),rz(41)@rx(-4))
        np.testing.assert_allclose(a@z['yaw'],rz(-33)@rx(2),atol=1e-8)
    def test_bad_rotation(self):
        for r in [np.zeros((3,3)),np.diag([1.,1.,-1.]),np.full((3,3),np.nan)]:
            with self.assertRaises(ValueError):hypotheses(np.eye(3),np.eye(3),r,np.eye(3))
    def test_rate(self):
        t=np.array([100,102,107,122],dtype=np.int64)
        g=np.array([[1.],[1.],[3.],[3.]])
        self.assertAlmostEqual(integral(t,g,100,118,15)[0]*1e9,45.)
    def test_median(self):
        rows=np.array([[3.,1.,9.,10.,12.,19.],[4.,7.,6.,34.,1.,21.]])
        np.testing.assert_allclose(cells_median(rows,np.array([0,0,0,1,1,2])),[11.,17.5])
