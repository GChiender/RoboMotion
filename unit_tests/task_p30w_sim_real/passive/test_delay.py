import unittest
import numpy as np
from delay import half_step


class HipStep(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-30,32,2,dtype=np.int64)*1_000_000+450000
        self.tau=np.full(len(self.t),8.)

    def test_delta_sign_baseline_and_sustained_samples(self):
        self.tau[15]=3.
        self.tau[17:]=3.
        self.assertEqual(half_step(self.t,self.tau,-8.),4.45)
        self.assertEqual(half_step(self.t,-self.tau,8.),4.45)

    def test_reject_opposite_motion_and_unconfirmed_hit(self):
        self.tau[15:]=14.
        with self.assertRaises(ValueError):
            half_step(self.t,self.tau,-8.)
        self.tau[-2:]=0.
        with self.assertRaises(ValueError):
            half_step(self.t,self.tau,-8.)

    def test_reject_gap_weak_or_moving_reference(self):
        self.tau[17:]=3.
        bad_t=self.t.copy()
        bad_t[16:]+=5_000_000
        with self.assertRaises(ValueError):
            half_step(bad_t,self.tau,-8.)
        self.tau[0:15:2]=10.
        with self.assertRaises(ValueError):
            half_step(self.t,self.tau,-1.)
