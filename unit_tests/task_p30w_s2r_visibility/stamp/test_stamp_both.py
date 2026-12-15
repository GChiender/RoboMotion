import unittest
from s2r_visibility.stamp_both import both
class TestBoth(unittest.TestCase):
    def test_previous_missing(self):
        self.assertEqual(both({4,6},{6},{6}),set())
    def test_two_bounds(self):
        self.assertEqual(both({5,6,7,9,10},{6,7,9,10},{6,7,9,10}),{6,7,10})
    def test_two_cams(self):
        self.assertEqual(both({5,6,7},{6},{7}),set())
