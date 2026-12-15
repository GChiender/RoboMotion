from unittest import TestCase
from s2r_linkbudget.speed_gate import decision

Q=dict(gain_ms=3.,tail_ms=0.,alarm_ms=0.,differences=0)
class Adoption(TestCase):
    def test_both(self):
        self.assertTrue(decision([Q,Q]))
        self.assertFalse(decision([Q]))
    def test_drift(self):
        for key,value in [('gain_ms',2.99),('tail_ms',0.01),('alarm_ms',0.01),('differences',1),('gain_ms',float('nan'))]:
            self.assertFalse(decision([Q,dict(Q,**{key:value})]),key)
