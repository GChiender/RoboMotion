import numpy as np
import unittest
from s2r_contact import full


class Rollout(unittest.TestCase):
    def test_peak(self):
        a=np.radians([0.,.5,45.,45.01,80.,40.])
        q=np.c_[np.sin(a/2),np.zeros((6,2)),np.cos(a/2)]
        self.assertEqual(full.first_tip(q),3)
        self.assertIsNone(full.first_tip(q[:2]))
    def test_score_clip(self):
        x=dict(ns=np.arange(1,21)*1000000,imu_ns=np.arange(1,21)*1000000)
        x.update(q_or_v_error=np.ones((20,16)),gyro_error=np.ones((20,3)),tilt=np.ones(20),yaw_error=np.ones(20))
        x['q_or_v_error'][10:]=0.
        r=full.scores(x,0,10000000)
        self.assertEqual(r['n'],10)
        self.assertAlmostEqual(r['speed'],1.)
