from unittest import TestCase
import coordinates as c


class Direction(TestCase):
    def test_asymmetric_effect_not_opposite_sides(self):
        self.assertTrue(c.straddles(1, 0, 2))
        self.assertFalse(c.straddles(1, 2, 3))
        self.assertFalse(c.straddles(1, 1, 2))
