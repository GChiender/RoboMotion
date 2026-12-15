from s2r_impact.sector import visible
import unittest
class Sector(unittest.TestCase):
    def test_front(self):
        self.assertTrue(visible((0,0,0),(.63,.96)))
        self.assertFalse(visible((0,0,0),(.64,.96)))
    def test_original(self):
        for x in (-.40,0.,.63,.64,1.90):
            self.assertFalse(visible((0,0,0),(x,-.84)))
    def test_empty(self):
        self.assertTrue(visible((0,0,0),None))
    def test_bad(self):
        self.assertFalse(visible((0,0,0),(float('nan'),1.2)))
