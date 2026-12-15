import unittest
import numpy as np
from passive import static_scale, require_damping


class Calibration(unittest.TestCase):
    def test_median_per_leg_then_maximum_and_rounding(self):
        m=np.tile([3.98,-4.14,3.82,3.99],(80,1))
        m[1,2]=222
        self.assertEqual(static_scale(m),4.5)
        self.assertEqual(static_scale(np.full((80,4),4.5)),4.5)

    def test_one_leg_or_nan_not_allowed(self):
        for m in [np.zeros((80,1)),np.full((80,4),np.nan),np.ones((1,4))]:
            with self.assertRaises(ValueError):
                static_scale(m)


class Hold(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(30,dtype=np.int64)*2_000_000+1796983167599787503
        self.cmd=np.zeros((30,16,7))
        self.cmd[:,:,4]=5.
        self.cmd[:,3::4,4]=2.
        self.cmd[:4,:,3]=500.
        self.cmd[:,:,6]=np.arange(30)[:,None]

    def check(self, t=None):
        require_damping(self.t if t is None else t,self.cmd,self.t[4],self.t[-1])

    def test_ignore_heart_and_preceding_active_drive(self):
        self.check()

    def test_cannot_let_active_inputs_or_gain_changes_into_static_reference(self):
        for col in [1,2,3,4,5]:
            self.cmd[10,3,col]+=1
            with self.subTest(col=col), self.assertRaises(ValueError):
                self.check()
            self.cmd[10,3,col]-=1

    def test_reject_truncation_and_missing_start(self):
        with self.assertRaises(ValueError):
            require_damping(self.t,self.cmd,self.t[4],self.t[-1]+10_000_000)
        with self.assertRaises(ValueError):
            require_damping(self.t,self.cmd,self.t[4]+1,self.t[-1])
