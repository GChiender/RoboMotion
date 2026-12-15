import unittest
import numpy as np
from s2r_recovery.validate import range_check
from s2r_recovery.delivery import Range,Prior

class DelayedCheck(unittest.TestCase):
    def sample(self,method):
        a=method()
        for t in range(-120,200,20):a.read(t,t<0 or t>40)
        return np.array(a.records)
    def test_unobserved(self):
        self.assertTrue(range_check(self.sample(Range)))
    def test_raw_leak(self):
        self.assertFalse(range_check(self.sample(Prior)))
    def test_missing_veto(self):
        a=self.sample(Range);a[9,5]=1
        self.assertFalse(range_check(a))
    def test_bad_clock(self):
        a=self.sample(Range);a[6,1]+=20
        self.assertFalse(range_check(a))
