from s2r_newaisle.grip_fall import length
import unittest

class TaperTest(unittest.TestCase):
    def test_G5_speed(self):
        self.assertAlmostEqual(float(length(0)),8.)
        self.assertAlmostEqual(float(length(.1)),4.005)
        self.assertAlmostEqual(float(length(-.1)),4.005)
        self.assertLess(float(length(3)),.02)
    def test_G5_invalid(self):
        for x in (float('nan'),float('inf')):
            with self.assertRaises(ValueError):length(x)
