from unittest import TestCase
from s2r_unified.bounds import intersects,screen
class IntervalTests(TestCase):
    def test_interior(self):self.assertTrue(intersects(0,2,1,3))
    def test_left(self):self.assertFalse(intersects(5,6,2,5))
    def test_right(self):self.assertFalse(intersects(5,6,6,8))
    def test_enclosed(self):self.assertTrue(intersects(5,6,4,8))
    def test_bad(self):
        with self.assertRaises(ValueError):intersects(5,6,9,8)
    def test_gap(self):self.assertEqual(screen(-1,1,1),'gap')
    def test_4(self):self.assertEqual(screen(-4,4,0),'within')
    def test_low(self):self.assertEqual(screen(-9,-4,0),'uncertain')
    def test_high(self):self.assertEqual(screen(4.01,7,0),'outside')
    def test_invalid(self):
        with self.assertRaises(ValueError):screen(3,2,0)
