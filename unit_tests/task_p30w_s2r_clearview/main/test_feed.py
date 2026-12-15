import unittest
from s2r_clearview.feed import pose_clock

class TestFeed(unittest.TestCase):
    def test_warm(self):
        self.assertEqual(pose_clock(-70),-80)
    def test_never_future(self):
        for s in range(-120,5000,50):
            t=pose_clock(s)
            self.assertTrue(t<=s<t+20 and t%20==0)
    def test_invalid(self):
        for s in (True,1.,0,-170):
            with self.assertRaises(ValueError):pose_clock(s)
