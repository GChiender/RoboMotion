import unittest
from s2r_recovery.recheck import observe

class TestWindow(unittest.TestCase):
    def query(self,**ed):
        v=dict(t=6000,since=5900,stamp=5960,active=True,prior=None,healthy=True,blocked=True,stopped=True,
               clear=True,rgb=True,age=130,now=6000)
        return observe(**{**v,**ed})
    def test_first(self):
        self.assertTrue(self.query())
    def test_no_credit(self):
        for x in (0,5600,5900,6000):
            self.assertFalse(self.query(prior=x))
    def test_incomplete(self):
        for k in ('active','healthy','stopped','clear','rgb','blocked'):
            self.assertFalse(self.query(**{k:False}))
    def test_age(self):
        for a in (231,-1,None,float('nan')):
            self.assertFalse(self.query(age=a))
    def test_clock(self):
        for changes in (dict(stamp=6010),dict(stamp=5800),dict(now=5980),dict(since=6000),dict(since=5920),dict(since=None)):
            self.assertFalse(self.query(**changes))
