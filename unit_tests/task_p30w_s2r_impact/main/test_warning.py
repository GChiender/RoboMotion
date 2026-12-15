import unittest
from s2r_impact.warning import threshold
class Window(unittest.TestCase):
    def test_nonmonotone(self):
        self.assertEqual(threshold([(0,2),(80,-1),(160,2),(240,1)]),160)
    def test_tangent(self):
        self.assertIsNone(threshold([(0,0)]))
    def test_invalid(self):
        with self.assertRaises(ValueError):threshold([(0,2),(80,1),(80,3)])
    def test_all(self):
        self.assertEqual(threshold([(0,.01),(80,1)]),0)
    def test_infinite(self):
        with self.assertRaises(ValueError):threshold([(0,float('inf'))])
