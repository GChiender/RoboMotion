import unittest
import numpy as np
from metrics import fit_score, travel, MS


class Calibration(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-40,230,2,dtype=np.int64)*MS
        self.q=np.column_stack([-self.t,self.t])/1e9
        self.q[self.t<0]=0.
        self.dq=np.column_stack([-np.ones(len(self.t)),np.ones(len(self.t))])
        self.dq[self.t<0]=0.

    def test_no_fitting_from_late_motion_or_pre_release(self):
        other=self.q.copy()
        other[(self.t>=200*MS)|(self.t<0)]+=5.
        self.assertEqual(fit_score(self.t,self.q,self.dq,other,self.dq),0.)

    def test_velocity_and_position_errors_have_equal_relative_weight(self):
        self.assertAlmostEqual(fit_score(self.t,self.q,self.dq,self.q*1.2,self.dq),.02)
        self.assertAlmostEqual(fit_score(self.t,self.q,self.dq,self.q,self.dq*1.2),.02)

    def test_cannot_score_gap_missing_hip_or_degenerate_window(self):
        bad=self.t.copy()
        bad[44:]+=5*MS
        with self.assertRaises(ValueError):
            fit_score(bad,self.q,self.dq,self.q,self.dq)
        for x in [self.q[:,:1],np.full_like(self.q,np.nan),self.q*0]:
            with self.assertRaises(ValueError):
                fit_score(self.t,x,self.dq,x,self.dq)


class Travel(unittest.TestCase):
    def setUp(self):
        self.t=(np.arange(-4,302,2)*MS+123).astype(np.int64)
        self.q=np.zeros_like(self.t,dtype=float)
        self.q[0]=-.3
        self.q[10]=.3
        self.q[31]=-.201
        self.q[60:]=-.2

    def test_first_directed_three_frame_hit_on_original_grid(self):
        self.assertEqual(travel(self.t,self.q,-1),int(self.t[60]))
        self.assertEqual(travel(self.t,-self.q,1),int(self.t[60]))

    def test_no_borrowing_confirmation_at_300ms(self):
        self.q[60:-3]=0
        self.assertIsNone(travel(self.t,self.q,-1))

    def test_gap_disallows_confirmation(self):
        self.t[61:]+=6*MS
        with self.assertRaises(ValueError):
            travel(self.t,self.q,-1)
