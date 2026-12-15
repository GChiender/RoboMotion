from s2r_unified.wait import Pause
from unittest import TestCase
class WaitTests(TestCase):
    def test_still(self):self.assertEqual(Pause().tick(3000,0,12,(1,1),1),0)
    def test_duplicate(self):
        g=Pause();g.tick(3000,0,12,(1,1),2)
        self.assertEqual(g.tick(3040,0,12,(1,1),0),0)
    def test_new_same_side(self):
        g=Pause();g.tick(3000,0,12,(1,1),2)
        self.assertEqual(g.tick(3100,0,13,(2,1),0),0)
    def test_new_changed(self):
        g=Pause();g.tick(3000,0,12,(1,1),2)
        self.assertEqual(g.tick(3100,0,13,(1,2),0),1)
    def test_transfer(self):
        g=Pause();g.tick(3000,0,12,(1,1),2)
        self.assertEqual(g.tick(3100,0,13,(1,2),1),0)
    def test_limit(self):
        g=Pause();g.tick(7900,0,12,(1,1),2)
        self.assertEqual(g.tick(8000,0,13,(2,2),0),-1)
        self.assertEqual(g.tick(8220,0,15,(3,3),0),-1)
    def test_below(self):
        g=Pause();g.tick(7900,0,12,(1,1),2)
        self.assertEqual(g.tick(7980,0,13,(2,2),0),1)
    def test_reset(self):
        g=Pause();g.tick(7900,0,12,(1,1),2)
        g.tick(7980,0,13,(1,2),0)
        self.assertEqual(g.tick(15800,9000,85,(1,2),0),1)
