import unittest
from s2r_wheelphase.tables import mean,screen
class TestAggregate(unittest.TestCase):
    def test_average(self):
        self.assertAlmostEqual(mean([[1,1,1],[3]]),5**.5)
    def test_no_data(self):
        with self.assertRaises(ValueError):mean([[],[2]])
    def test_invalid(self):
        with self.assertRaises(ValueError):mean([[float('inf')]])
    def test_direction(self):
        self.assertFalse(screen([.8,1.01],[1,1]))
        self.assertTrue(screen([.9,.95],[1,1.1]))
    def test_regression(self):
        self.assertFalse(screen([.8,.95],[1,1.1001]))
    def test_missing(self):
        with self.assertRaises(ValueError):screen([.9],[])
