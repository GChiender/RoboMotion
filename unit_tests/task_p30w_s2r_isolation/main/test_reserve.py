import unittest
from s2r_isolation.reserve import wait_for,windows

class Hold(unittest.TestCase):
    def test_only_after_tight(self):
        self.assertEqual(wait_for(159999999,25_000_000),0)
        self.assertEqual(wait_for(160000000,25_000_000),27_000_000)
        self.assertEqual(wait_for(166000000,53_000_000),0)
        self.assertEqual(wait_for(166000000,0),30_000_000)
    def test_bad_times(self):
        for a,b in [(-1,1),(0,-1),(True,1),(1,1.25)]:
            with self.assertRaises(ValueError):wait_for(a,b)
    def test_order(self):
        self.assertTrue(all(0<=i<=8074-392 for i,_ in windows()))
        self.assertEqual(windows(),[(2576,0),(2576,1),(7682,1),(7682,0)])
