import unittest
from s2r_initial.registry import check_outcome


class Registry(unittest.TestCase):
    def setUp(self):
        self.ok=dict(outcome='complete',returned=1,tasks=25,ack=25,checks=3,alarm_station=0,hold_ms=0)
        self.stop=dict(outcome='panel_alarm',returned=0,tasks=25,ack=8,checks=2,alarm_station=2,hold_ms=600)
    def test_pass(self):
        for row in [self.ok,self.stop]:self.assertIsNone(check_outcome(row))
    def test_early_return(self):
        for k,v in [('ack',24),('returned',0),('alarm_station',1)]:
            with self.assertRaises(ValueError):check_outcome({**self.ok,k:v})
    def test_no_credit_after_alarm(self):
        for k,v in [('ack',25),('returned',1),('hold_ms',580),('checks',3),('outcome','timeout')]:
            with self.assertRaises(ValueError):check_outcome({**self.stop,k:v})
