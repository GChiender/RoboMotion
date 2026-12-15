import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from s2r_reserve.cam_probe import relative, enabled, shift_ray

class TestProbe(unittest.TestCase):
    def test_in_body_frame(self):
        base=Rotation.from_euler('X',45,degrees=True)
        q=(base*Rotation.from_euler('Z',[0,30,60],degrees=True)).as_quat()
        q[1]*=-1
        np.testing.assert_allclose(relative([0,5,10],q,[1],[8]),[[0.,0.,42.]],atol=1e-8)
    def test_out(self):
        with self.assertRaises(ValueError):relative([0,5],np.tile([0,0,0,1],(2,1)),[0],[6])
    def test_quaternion(self):
        with self.assertRaises(ValueError):relative([0,5],np.tile([0,0,0,.95],(2,1)),[0],[3])
    def test_gap(self):
        with self.assertRaises(ValueError):relative([0,7],np.tile([0,0,0,1],(2,1)),[0],[3])
    def test_phase_gap(self):
        self.assertFalse(enabled({1,3},3,True,True))
        self.assertFalse(enabled({1,2,3},3,False,True))
        self.assertTrue(enabled({1,2,3},3,True,True))
    def test_depth(self):
        r=shift_ray(np.array([[0,0,1.],[0,0,1.]]),np.array([1.,3.]),np.zeros(3),.03)
        np.testing.assert_allclose(r[:,0]/r[:,2],[-.03,-.01])
