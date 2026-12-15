import unittest
from s2r_reentry.gate import Forecast

class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.g=Forecast('U801')
    def hit(self,t=0,hit=True,inner=False):
        packets=[('U801',k,k+80,hit,'ok') for k in range(t-99,t-79) if (k+120)%50==0]
        if t==0:packets=[('U801',-120,-40,hit,'ok')]
        return self.g.advance(t,packets,inner)
    def test_release(self):
        self.hit()
        self.assertFalse(self.g.permit(0,False))
        self.assertFalse(self.g.permit(0,True))
        self.hit(20,False)
        self.assertFalse(self.g.permit(20,False))
        self.hit(40,False,True)
        self.assertFalse(self.g.permit(40,True))
        self.hit(60,False)
        self.assertFalse(self.g.permit(60,False))
        self.assertTrue(self.g.permit(60,True))
    def test_disappear(self):
        for t in range(0,3520,20):
            self.hit(t,t==0)
            self.assertFalse(self.g.permit(t,False))
        self.assertEqual(self.g.phase,'review')
    def test_recent(self):
        self.hit(0,False)
        self.assertTrue(self.g.permit(0,False))
        self.assertFalse(self.g.permit(20,False))
    def test_inner_only(self):
        self.hit(0,False,True)
        self.assertTrue(self.g.permit(0,False))
    def test_bad_and_stale(self):
        for item in [('U811',-120,-40,True,'ok'),('U801',-120,-40,False,'uncertain'),('U801',-120,-40,0,'ok'),('U801',-70,10,True,'ok')]:
            g=Forecast('U801')
            g.advance(0,[item],False)
            self.assertFalse(g.permit(0,True))
        self.hit(0,False)
        self.g.advance(20,[],False)
        self.g.advance(40,[],False)
        self.assertFalse(self.g.permit(40,True))
    def test_order(self):
        for stamp in (-120,-20):
            g=Forecast('U801')
            g.advance(0,[('U801',-120,-40,False,'ok')],False)
            g.advance(20,[('U801',stamp,stamp+80,False,'ok')],False)
            self.assertFalse(g.permit(20,True))
