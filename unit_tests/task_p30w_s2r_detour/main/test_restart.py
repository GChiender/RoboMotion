from unittest import TestCase
from s2r_detour.restart import stale

class Restart(TestCase):
    def test_gap_straddling_tick(self):
        for local in (9020,9980,10000):
            self.assertTrue(stale(True,True,True,local,9000))
    def test_no_stale_credit(self):
        for local,old in ((9000,9000),(8720,9000),(8720,None)):
            self.assertFalse(stale(True,True,True,local,old))
    def test_only_add_denial(self):
        for a in [(False,True,True),(True,False,True),(True,True,False)]:
            self.assertFalse(stale(*a,10000,9000))
