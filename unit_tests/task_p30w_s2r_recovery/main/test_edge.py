import unittest
from s2r_recovery.edge import warning

class Warning(unittest.TestCase):
    def test_close(self):
        self.assertFalse(warning((0,0,0),(1,.95)))
    def test_bounds(self):
        self.assertFalse(warning((0,0,0),(1,-.96)))
        self.assertTrue(warning((0,0,0),(1,.97)))
    def test_blind(self):
        self.assertTrue(warning((0,0,0),(-1,.4)))
        self.assertTrue(warning((0,0,0),None))
    def test_translated(self):
        self.assertFalse(warning((1,1,0),(2,.1)))
