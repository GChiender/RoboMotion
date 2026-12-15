from unittest import TestCase
import numpy as np
from s2r_rebound import pair_history as h
class History(TestCase):
    def test_no_decision_until_upper_sample(self):
        imu=(np.array([2,12]),np.array([14,29]),np.array([[0,0,0,1],[0,0,1,0]]))
        self.assertEqual(h.sample(imu,7)[1],29)
    def test_exact_sample(self):
        imu=(np.array([2,12]),np.array([14,29]),np.array([[0,0,0,1],[0,0,1,0]]))
        self.assertEqual(h.sample(imu,2)[1],14)
    def test_skip_large_gap(self):
        imu=(np.array([2,12000002]),np.array([14,29]),np.array([[0,0,0,1],[0,0,1,0]]))
        with self.assertRaises(ValueError):h.sample(imu,7)
    def test_outside_window(self):
        imu=(np.array([2,12]),np.array([14,29]),np.array([[0,0,0,1],[0,0,1,0]]))
        for t in [1,13]:
            with self.assertRaises(ValueError):h.sample(imu,t)
    def test_halfway_spin(self):
        imu=(np.array([2,12]),np.array([14,29]),np.array([[0,0,0,1],[0,0,1,0]]))
        self.assertAlmostEqual(h.yaw(h.sample(imu,7)[0]),90)
    def test_quaternion_shortest_route(self):
        imu=(np.array([2,12]),np.array([14,29]),np.array([[0,0,0,1],[0,0,0,-1]]))
        self.assertAlmostEqual(h.yaw(h.sample(imu,7)[0]),0)
    def test_rotation_order(self):
        q=np.array([0.,0.,0.,1.])
        x=h.advance(q,[90.,0.,0.])
        self.assertAlmostEqual(h.yaw(h.advance(x,[0.,90.,0.])),90)
    def test_rotation_wrap(self):
        q=np.array([0.,0.,0.,1.])
        a=h.advance(q,[0.,0.,175.])
        b=h.advance(a,[0.,0.,10.])
        self.assertAlmostEqual(h.wrap(h.yaw(b)-h.yaw(a)),10)
