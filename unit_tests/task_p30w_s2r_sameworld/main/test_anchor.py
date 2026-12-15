import unittest
from s2r_clearview.veto import Observe
class Continuity(unittest.TestCase):
    def anchor(self,watch,t):
        from s2r_sameworld.anchor import anchor
        return anchor(watch,t)
    def test_fresh(self):
        v=Observe()
        self.assertFalse(v.step(412400,0.,True,True,True,False))
        self.assertEqual(v.stage,'review')
        v=Observe()
        self.anchor(v,412200)
        self.assertTrue(v.step(412400,0.,True,True,True,False))
        self.assertFalse(v.step(412600,.1,True,True,True,False))
        for t in range(412800,415600,200):
            self.assertFalse(v.step(t,.1,True,True,True,False))
        self.assertTrue(v.step(415600,.1,True,True,True,False))
    def test_gap_or_stale(self):
        for t,fresh in [(412200,True),(412600,True),(412400,False)]:
            v=Observe();self.anchor(v,412200)
            self.assertFalse(v.step(t,0.,True,True,fresh,False))
            self.assertEqual(v.stage,'review')
            with self.assertRaises(ValueError):self.anchor(v,412200)
    def test_invalid(self):
        for t in (-200,0,True,412201,412200.):
            with self.assertRaises(ValueError):self.anchor(Observe(),t)
