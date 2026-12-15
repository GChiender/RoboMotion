import unittest
from math import pi
from s2r_jointpatrol import audit

class TestPolicy(unittest.TestCase):
    def test_late_forecast_action_must_not_be_dropped(self):
        # V905, 266720 ms, approach before the learned yaw offset.
        q=audit.instant(15.09947,9.933957,2.33848)
        g=[15.,10.]; h=3*pi/4
        raw=audit.gc.approach(q,g,h,True)
        row=[1.,4.,*raw,.15,raw[1],.1382117]
        row[-1]=raw[2]+.14*(.12-(.09947+.066043)/2**.5)/.02
        self.assertAlmostEqual(audit.forecast(q,g,h,row)[2],.1382117,places=7)
        row[1]=0
        with self.assertRaises(ValueError):audit.forecast(q,g,h,row)
