import unittest
from s2r_pairpath import stages as f
class Stage(unittest.TestCase):
    def test_critical_path(self):
        self.assertEqual(f.intervals([1,4,12,12,24]),[3,8,0,12])
        with self.assertRaises(ValueError):f.intervals([1,4,3,6])
    def test_lenses(self):
        self.assertEqual(f.slots(0),(0,2))
        self.assertEqual(f.slots(1),(1,3))
        with self.assertRaises(ValueError):f.slots(2)
    def test_rollover(self):
        self.assertEqual(f.delivery(140_000_001),160_000_000)
        self.assertEqual(f.delivery(140_000_000),140_000_000)
