import unittest
from s2r_earlystop.newworld import lateral
class Crossing(unittest.TestCase):
    def test_return(self):
        self.assertIsNone(lateral(1,2540,True,False))
        self.assertAlmostEqual(lateral(1,2540,True,True),.72)
    def test_boundaries(self):
        self.assertIsNone(lateral(1,1440,True,True))
        self.assertIsNone(lateral(1,3980,True,True))
        self.assertAlmostEqual(lateral(-1,-3648,True,False),3.)
        self.assertIsNone(lateral(-1,-3649,True,False))
        self.assertAlmostEqual(lateral(-1,0,True,False),.72)
