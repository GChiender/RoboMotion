import unittest
import numpy as np
from s2r_floorframe.mask_model import shift_joints,ray_class,recover

class Model(unittest.TestCase):
    def test_zero_point(self):
        x=np.arange(23,dtype=float)
        origin=np.arange(23,dtype=float)*.1
        target=np.ones(23)*.25
        q=shift_joints(x,origin,target)
        self.assertTrue(np.array_equal(q[:7],x[:7]))
        self.assertTrue(np.allclose(q[7:],x[7:]-origin[7:]+target[7:]))
        self.assertTrue(np.array_equal(x,np.arange(23,dtype=float)))
    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            shift_joints(np.full(23,np.nan),np.zeros(23),np.zeros(23))
    def test_kinematics(self):
        raw=np.arange(46,dtype=float)
        raw[3:7]=[1.,0.,0.,0.]
        q=recover(raw,np.arange(22,6,-1))
        self.assertEqual(q[22],13.)
        self.assertEqual(q[7],28.)
    def test_broken(self):
        with self.assertRaises(ValueError):recover(np.ones(46),np.ones(16,dtype=int)*7)
    def test_class(self):
        self.assertEqual(ray_class('base_link'),'trunk')
        self.assertEqual(ray_class('FR_foot'),'wheel')
        self.assertEqual(ray_class('RL_thigh'),'leg')
        self.assertEqual(ray_class('FL_hip'),'leg')
        with self.assertRaises(ValueError):ray_class('room')
