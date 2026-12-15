import unittest
from s2r_dispatch import crouch_report as report


class VerifyReport(unittest.TestCase):
    def test_arrival_requires_recenter(self):
        a=dict(long_stop=True,full_support=True,loop_mm=79.,loop_yaw_deg=-5.)
        self.assertTrue(report.recentered(a))
        self.assertFalse(report.recentered(dict(a,loop_yaw_deg=-5.01)))
        self.assertFalse(report.recentered(dict(a,full_support=False)))
        self.assertFalse(report.recentered(dict(a,long_stop=False)))
        self.assertFalse(report.recentered(dict(a,loop_mm=81.)))
