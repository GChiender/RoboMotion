import unittest
import numpy as np
from support import inferred_pitch


class Support(unittest.TestCase):
    def test_positive_pitch_with_yaw_sign_flip_and_unrelated_motion(self):
        t = np.arange(1001, dtype=np.int64)*5_000_000
        imu = np.zeros((len(t),10))
        # 90 degrees world yaw after 4 degrees body pitch.
        p = np.radians(2.)
        imu[:,6:] = np.array([-np.sin(p), np.sin(p),np.cos(p),np.cos(p)])/np.sqrt(2)
        imu[::2,6:] *= -1
        imu[(t<1_500_000_000)|(t>3_000_000_000),6:] = [0,0,0,1]
        self.assertAlmostEqual(inferred_pitch(t,imu),np.radians(4),places=9)

    def test_absent_window_is_not_zero_pitch(self):
        with self.assertRaises(ValueError):
            inferred_pitch(np.arange(10), np.ones((10,10)))
