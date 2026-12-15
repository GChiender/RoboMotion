from unittest import TestCase
from s2r_unseen.hold import terminal
class Expired(TestCase):
    def test_repeated_hold(self):
        try: t=terminal([0,1,1,0,0]+[1]*405,8100,[[20,60,40]])
        except ValueError:t=None
        self.assertEqual(t,100)
    def test_single(self):
        self.assertEqual(terminal([0,1,1]+[1]*403,8020,[]),20)
    def test_incorrect(self):
        for t in [8080,8120]:
            with self.assertRaises(ValueError):terminal([0,1,1,0,0]+[1]*405,t,[[20,60,40]])
    def test_missing_restarts(self):
        with self.assertRaises(ValueError):terminal([0,1,1,0,0]+[1]*405,8100,[])
    def test_after_release(self):
        with self.assertRaises(ValueError):terminal([0]+[1]*398+[0]*4,8020,[])
