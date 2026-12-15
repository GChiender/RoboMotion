import unittest
from s2r_split.arrival import latest
class Arrive(unittest.TestCase):
    def test_tight(self):
        self.assertEqual(latest(40,[5,8],[12,34],[50,None]),(55,1))
    def test_no_early(self):
        self.assertEqual(latest(42,[5,8],[12,31],[None,None]),(42,0))
        self.assertEqual(latest(41,[5,8],[12,31],[11,34]),(42,2))
    def test_invalid(self):
        for bad in (True,-1,'32'):
            with self.assertRaises(ValueError):latest(21,[5,8],[6,9],[12,bad])
        with self.assertRaises(ValueError):latest(21,[5,8],[6,9],[12])
