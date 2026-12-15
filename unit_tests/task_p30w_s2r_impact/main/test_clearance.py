import unittest
from s2r_impact.clearance import closest
class Geometry(unittest.TestCase):
    def test_corner(self):
        self.assertEqual(closest(.60,-.36),(.497,-.308))
    def test_side(self):
        self.assertEqual(closest(-.1,.6),(-.1,.308))
    def test_inside(self):
        self.assertEqual(closest(.48,.1),(.497,.1))
    def test_center(self):
        self.assertEqual(closest(.0,.0),(0.,.308))
    def test_invalid(self):
        with self.assertRaises(ValueError):closest(float('nan'),0)
