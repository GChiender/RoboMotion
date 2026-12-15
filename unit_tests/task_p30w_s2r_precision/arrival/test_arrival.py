import math,unittest
from s2r_precision.arrival import correct

class Arrival(unittest.TestCase):
    def test_moderate(self):
        for s in (-1,1):
            raw=[.15,.005,s*.07]
            sent=correct(raw,.09,math.radians(s*.75),True)
            self.assertEqual(sent[:2],raw[:2])
            self.assertAlmostEqual(sent[2],s*.14)
            self.assertEqual(raw[2],s*.07)

    def test_revoked(self):
        self.assertEqual(correct([.15,0.,.1],.11,.02,False),[0.,0.,0.])

    def test_not_forward(self):
        for raw in ([0.,0.,0.],[0.,0.,.5],[-.15,0.,.21]):
            self.assertEqual(correct(raw,.09,.02,True),raw)

    def test_interval(self):
        raw=[.15,0.,.1]
        for a in (.024,.2,.5,-.2):
            self.assertEqual(correct(raw,a,.02,True),raw)

    def test_small(self):
        raw=[.15,0.,.1]
        for e in (0.,-.1,.375):
            self.assertEqual(correct(raw,.09,math.radians(e),True),raw)

    def test_limit(self):
        for s in (-1,1):
            self.assertEqual(correct([.15,0.,s*.62],.10,s*.05,True)[2],s*.65)

    def test_taper(self):
        self.assertAlmostEqual(correct([.15,0.,.11],.0395,.02,True)[2],.15)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            correct([.15,0.,.11],.0395,math.nan,True)
