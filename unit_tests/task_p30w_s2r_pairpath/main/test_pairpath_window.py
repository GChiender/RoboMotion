import unittest
from s2r_pairpath import window as w
class Clock(unittest.TestCase):
    def test_width(self):
        self.assertEqual(w.maximum(1_000_000,101_000_000,4_000,75_000_000),54_996_000)
        with self.assertRaises(ValueError):w.maximum(100,90,0,50)
    def test_d(self):
        for tag,expected in [('rx20',0),('rx20p14',1),('zeroDQ',8)]:
            p=w.profile(tag)
            self.assertEqual(w.expired(p).sum(),expected)
        self.assertTrue((w.profile('rx20p14')[:,1:5]-w.profile('rx20')[:,1:5]==14000000).all())
    def test_unregistered(self):
        for name in ('edge10','native','unknown'):
            with self.assertRaises(ValueError):w.profile(name)
