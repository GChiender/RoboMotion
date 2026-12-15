import unittest
from s2r_clearview.veto import Observe

class BlindTurn(unittest.TestCase):
    def setUp(self):
        self.g=Observe()

    def feed(self,t,h=0.,still=True,free=True,fresh=True,recovered=False):
        return self.g.step(t,h,still,free,fresh,recovered)

    def test_both_sides(self):
        for sign in (1,-1):
            self.g=Observe()
            self.assertTrue(self.feed(0))
            self.assertTrue(self.feed(200,sign*.049,False))
            self.assertFalse(self.feed(400,sign*.05,False))
    def test_new_evidence(self):
        self.feed(0)
        for t in range(200,3400,200):
            self.assertFalse(self.feed(t,.1,free=t!=1000))
        for t in range(3400,4200,200):
            self.assertFalse(self.feed(t,.08))
        self.assertTrue(self.feed(4200,.09))
    def test_resume(self):
        self.feed(0)
        self.assertFalse(self.feed(200,-.1,still=False))
        self.assertFalse(self.feed(400,-.2,free=False,recovered=True))
        self.assertTrue(self.feed(600,-.2,recovered=True))
    def test_fault_latches(self):
        for time,value in [(0,0.),(220,.2),(200,float('nan')),(200,float('inf'))]:
            self.g=Observe()
            self.feed(0)
            self.assertFalse(self.feed(time,value))
            self.assertFalse(self.feed(400,.1,recovered=True))
    def test_lost(self):
        self.assertFalse(self.feed(0,fresh=False))
        self.assertFalse(self.feed(200))
    def test_zero_drift(self):
        for t in range(0,6000,200):self.assertTrue(self.feed(t,.001))
