from s2r_precision.arrival_side import bend
import unittest

class Side(unittest.TestCase):
    def test_oblique(self):
        for s in [-1,1]:
            raw=[.15,.01,.04*s]
            sent=bend(raw,.09,.02*s,True)
            self.assertAlmostEqual(sent[2],s*.12)
            self.assertEqual(sent[:2],raw[:2])
    def test_decay(self):
        self.assertAlmostEqual(bend([.15,0.,0.],.0395,.03,True)[2],.07)
    def test_stationary(self):
        self.assertEqual(bend([0.,0.,.4],.1,.02,True),[0.,0.,.4])
        self.assertEqual(bend([.15,0.,.4],.1,.02,False),[0.,0.,0.])
    def test_near(self):
        for a,b in [(.024,.06),(.20,.03),(.1,.01),(.1,0.)]:
            self.assertEqual(bend([.15,0.,0.],a,b,True),[.15,0.,0.])
    def test_limit(self):
        self.assertEqual(bend([.15,0.,.6],.1,.04,True),[.15,0.,.65])
