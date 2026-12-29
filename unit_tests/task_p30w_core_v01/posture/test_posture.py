import unittest
import numpy as np
from core_v01 import posture


class Timings(unittest.TestCase):
    def test_no_clock_warp(self):
        times = posture.requests(10149993880, 16927991800)
        self.assertEqual(times.index("sit"), 508)
        self.assertEqual(len(times), 847)

    def test_gap(self):
        self.assertIsNone(posture.issue(np.array([0, 4000000]), 4))
        self.assertEqual(posture.issue(np.array([0, 4000001]), 4), "gap")
        self.assertEqual(posture.issue(np.array([0, 0]), 4), "clock")


class Sensors(unittest.TestCase):
    def test_gravity_no_yaw_bias(self):
        x = np.sqrt(.5)
        q = np.array([[1.,0,0,0], [0.,0,0,1], [x,x,0,0]])
        np.testing.assert_allclose(posture.down(q), [[0,0,-1],[0,0,-1],[0,-1,0]], atol=1e-12)

    def test_joint_and_imu_phase(self):
        from core_v01.controller import Q_STAND
        states, sensors, mit, _ = posture.simulate(
            Q_STAND.copy(), np.zeros(16), np.array([1.,0,0,0]),
            np.array([.01, .02, .03]), ["stand"] * 3)
        self.assertEqual(states.shape, (121,32))
        self.assertEqual(sensors.shape, (120,10))
        np.testing.assert_allclose(sensors[0, :4], [1.,0,0,0], atol=1e-10)
        np.testing.assert_allclose(sensors[0, 4:7], [.01,.02,.03], atol=1e-10)
        self.assertEqual(mit.shape, (3,16,6))
