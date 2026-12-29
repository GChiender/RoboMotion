import unittest
import floor_probe as fp


class Floor(unittest.TestCase):
    def test_zero_support_not_balanced(self):
        self.assertIsNone(fp.fractions([0.0] * 4))
        self.assertEqual(fp.fractions([1.0, 0.0, 0.0, 1.0]), (0.0, 1.0))
        self.assertEqual(fp.fractions([3.0, 1.0, 1.0, 0.0]), (0.6, 0.2))
