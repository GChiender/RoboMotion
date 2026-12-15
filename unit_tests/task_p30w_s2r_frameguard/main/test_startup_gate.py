from unittest import TestCase
from s2r_frameguard.startup import release
class Startup(TestCase):
    def test_candidate(self):
        self.assertEqual(release(True,True,True,3),(False,True))
    def test_wait(self):
        self.assertEqual(release(False,True,True,3),(False,False))
    def test_no_rearm(self):
        self.assertEqual(release(True,False,True,3),(True,False))
    def test_no_prior_release(self):
        self.assertEqual(release(True,True,False,3),(True,False))
    def test_single(self):
        self.assertEqual(release(True,True,True,1),(True,False))
