from s2r_mapshift.anchor import Compare
from unittest import TestCase
from math import radians,pi,nan
class Cross(TestCase):
    p=(0.,0.,0.)
    def test_deadline(self):
        c=Compare()
        self.assertFalse(c.fault(100,self.p,(0,*self.p)))
        self.assertFalse(c.fault(200,None,None))
        self.assertEqual(c.fault(220,None,None),'expired')
    def test_disagree(self):
        c=Compare()
        self.assertFalse(c.fault(100,self.p,(0,.04,0.,0.)))
        self.assertEqual(c.fault(200,self.p,(100,.0401,0.,0.)),'position')
        self.assertEqual(c.fault(300,self.p,(200,0.,0.,radians(1.501))),'heading')
    def test_wrap(self):
        self.assertFalse(Compare().fault(100,(0.,0.,pi-.001),(0,0.,0.,-pi+.001)))
    def test_corrupt(self):
        self.assertEqual(Compare().fault(100,self.p,(0,nan,0.,0.)),'invalid')
        self.assertEqual(Compare().fault(100,self.p,(10,0.,0.,0.)),'invalid')
    def test_latch(self):
        c=Compare()
        self.assertTrue(c.fault(100,self.p,(0,1.,0.,0.)))
        self.assertTrue(c.fault(120,None,None))
        self.assertFalse(c.fault(200,self.p,(100,*self.p)))
