import unittest
import numpy as np
from s2r_waitstation import load_math as L
class LoadTests(unittest.TestCase):
    def test_longitudinal_and_left_follow_yaw(self):
        x=np.array([0.,1.,0.])
        np.testing.assert_allclose(L.axes(x),np.eye(2))
        np.testing.assert_allclose(L.axes([-1,0,.2]),[[0,1],[-1,0]])
    def test_bad_axle(self):
        for a in [[0,0,1],[0,1,np.nan]]:
            with self.assertRaises(ValueError):L.axes(a)
    def test_body_local_roll(self):
        q=np.array([0.,0.,0.,1.])
        np.testing.assert_array_equal(L.tilt(q,0),q)
        a=np.radians(.25)/2.
        np.testing.assert_allclose(L.tilt(q,.25),[0,0,np.sin(a),np.cos(a)],atol=1e-15)
        np.testing.assert_allclose(L.tilt(q,-.25),[0,0,-np.sin(a),np.cos(a)],atol=1e-15)
    def test_invalid_perturbation(self):
        for q,x in [([1,0,0,0],1.),([0]*4,0),([0,1,0,np.nan],0)]:
            with self.assertRaises(ValueError):L.tilt(q,x)
    def test_slip_and_work(self):
        # At unit normal load, signed traction and speed along forward and left, their work rates.
        v=L.project([1],[[2,-4]],[[-3,2]],[[0,1]])
        np.testing.assert_allclose(v,[[1,2,-4,-3,2,-6,-8]])
    def test_yawed_slip(self):
        v=L.project([2],[[4,2]],[[-2,-3]],[[-1,0]])
        np.testing.assert_allclose(v,[[2,2,-4,-3,2,-6,-8]])
    def test_impossible(self):
        for n in (-1,np.nan):
            with self.assertRaises(ValueError):L.project([n],[[0,0]],[[0,0]],[[1,0]])
    def test_load_sign_and_limits(self):
        self.assertEqual(L.roll_moment('leftLoad'),-2.)
        self.assertEqual(L.roll_moment('rightLoad'),2.)
        for arm in ('C05_v100','SR9','plus','minus'):
            self.assertEqual(L.roll_moment(arm),0.)
        with self.assertRaises(ValueError):L.roll_moment('online')
    def test_triplet(self):
        self.assertEqual(L.sustained([-.04,.11,-.3,.05,.01]),.05)
        self.assertEqual(L.sustained([.1,.1,0,.2,.2]),0.)
    def test_invalid_triplet(self):
        for a in [[],[1,2],[0,1,np.nan]]:
            with self.assertRaises(ValueError):L.sustained(a)
