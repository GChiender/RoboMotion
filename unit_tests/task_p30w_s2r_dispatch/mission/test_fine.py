import unittest
from s2r_dispatch.fine import valid

class Replay(unittest.TestCase):
    def test_valid(self):
        self.assertTrue(valid(1e-7,[.08,5.,.01,.05]))
    def test_mismatch(self):
        self.assertFalse(valid(1.00001e-7,[0]*4))
        self.assertFalse(valid(float('nan'),[0]*4))
    def test_speed(self):
        for vals in [[0,0,.010021,0],[0,0,0,.050001],[.0801,0,0,0],[0,5.1,0,0],[float('nan'),0,0,0]]:
            self.assertFalse(valid(0,vals))
