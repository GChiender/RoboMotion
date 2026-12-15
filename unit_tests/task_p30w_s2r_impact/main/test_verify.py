from s2r_impact.verify import accepted
import unittest
class Tests(unittest.TestCase):
    def setUp(self):
        self.r=dict(strict='1',gap_mm='1',overlap_ms='0',missed='0',empty_stop='0',episodes='2',target='1',restarts='1',stopped='1')
    def test_ok(self):
        self.assertTrue(accepted(self.r))
    def test_touch(self):
        self.assertFalse(accepted(dict(self.r,gap_mm='0')))
    def test_partial_overlap(self):
        self.assertFalse(accepted(dict(self.r,overlap_ms='0.5')))
    def test_censored(self):
        self.assertFalse(accepted(dict(self.r,gap_mm='')))
    def test_missing_episode(self):
        self.assertFalse(accepted(dict(self.r,episodes='0')))
    def test_no_restart(self):
        self.assertFalse(accepted(dict(self.r,restarts='0')))
    def test_empty(self):
        self.assertTrue(accepted(dict(self.r,target='0',gap_mm='',episodes='0',stopped='0',restarts='0')))
    def test_extra_stop(self):
        self.assertFalse(accepted(dict(self.r,empty_stop='1')))
    def test_bad(self):
        self.assertFalse(accepted(dict(self.r,gap_mm='nan')))
