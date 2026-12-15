from s2r_headstart.delay import profile
import unittest
class Delay(unittest.TestCase):
    def test_boundary(self):
        arr=[44_980_000_000,45_000_000_000,45_060_000_000]
        initial=[62,64,65]
        self.assertEqual(profile('stall',arr,initial),[62,260000064,65])
        self.assertEqual(initial,[62,64,65])
    def test_continuous(self):
        self.assertEqual(profile('ahead',[100,150],[61,60]),[61,60])
    def test_no_coverage(self):
        with self.assertRaises(ValueError):profile('stall',[100,150],[61,60])
    def test_untrusted(self):
        for args in [('x',[10,20],[1,1]),('ahead',[1,2],[0,3]),('stall',[3,1],[2,1]),('ahead',[2],[3,4])]:
            with self.assertRaises(ValueError):profile(*args)
