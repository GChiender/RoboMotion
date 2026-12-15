import unittest
from s2r_lighting.pairing import totals

class Rates(unittest.TestCase):
    def sample(self,s='W101'):
        return dict(site=s,end_ms=100000,extra=0,terminal=0,wait_ms=0,complete=1,qualified=1,
                    unknown=0,restarts=0,frames=1001)
    def test_unresolved_is_not_a_recovery(self):
        a=self.sample()
        b=dict(self.sample('W102'),complete=0,qualified=0,end_ms=200000,terminal=1,extra=2,
               unknown=8,restarts=2,wait_ms=7600)
        t=totals([a,b])
        self.assertEqual(t['extra_per_hour'],36)
        self.assertEqual(t.get('recovered'),2)
        self.assertEqual(t.get('terminal'),1)
        self.assertEqual(t.get('wait_ms'),7600)
    def test_reject_duplicate_or_zero_duration(self):
        for cases in ([self.sample(),self.sample()],[dict(self.sample(),end_ms=0)],[]):
            with self.assertRaises(ValueError):totals(cases)
