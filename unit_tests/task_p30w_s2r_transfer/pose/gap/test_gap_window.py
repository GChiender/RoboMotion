import unittest
from s2r_transfer.pose_gap_window import interrupted


class Gaps(unittest.TestCase):
    def test_span(self):
        times=[60000,300000]
        self.assertTrue(interrupted(times,285400,300800))
        self.assertFalse(interrupted(times,300000,300800))
        self.assertTrue(interrupted(times,110000,120000))
        self.assertFalse(interrupted([60000,120000],110000,120000))
