import unittest
from s2r_async.clock_tools import adjacent,common,nearest,latency,kind
class TestClocks(unittest.TestCase):
    def test_two_clock(self):self.assertEqual(adjacent([2,5,6],[3,8,8],6,7),0)
    def test_no_pre(self):self.assertEqual(adjacent([2,5],[3,4],1,2),-1)
    def test_same_host(self):self.assertEqual(adjacent([2,5,6],[3,8,8],5,8),1)
    def test_inclusive(self):self.assertTrue(common(10,8,1,2,5))
    def test_skew(self):self.assertFalse(common(10,8,1,3,5))
    def test_nearest(self):self.assertEqual(nearest([2,5,6],4),1)
    def test_equidistant(self):self.assertEqual(nearest([2,6],4),0)
    def test_missing(self):self.assertEqual(nearest([2,6],7),-1)
    def test_interval(self):self.assertEqual(latency([11,13,15]),[2,2])
    def test_early(self):
        with self.assertRaises(ValueError):latency([2,1,3])
    def test_source(self):self.assertEqual(kind(73729),'SOE')
    def test_invalid(self):self.assertEqual(kind(0),'unknown')
