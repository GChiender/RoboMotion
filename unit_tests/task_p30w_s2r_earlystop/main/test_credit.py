import unittest
from s2r_earlystop import credit
class TestCredit(unittest.TestCase):
    def test_reset(self):
        for since,value in [(None,False),(1000,True),(1001,False),(1500,False),(1600,False)]:
            self.assertEqual(credit.clear(1500,True,True,True,since),value)
    def test_no_grants(self):
        for s,b in [(True,True),(False,True),(True,False),(False,False)]:
            self.assertFalse(credit.clear(2000,False,s,b,1000))
    def test_does_not_suspend(self):
        for s,b in [(False,True),(True,False),(False,False)]:
            self.assertTrue(credit.clear(1500,True,s,b,None))
    def test_no_early_credit(self):
        e=dict(t=120,now=120,since=0,stamp=110,active=True,prior=None,healthy=True,blocked=True,
               stopped=True,clear=True,rgb=True,age=10)
        self.assertTrue(credit.original(**e))
        self.assertFalse(credit.extra_observation(**e))
