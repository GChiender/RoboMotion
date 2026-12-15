import unittest

from s2r_transfer.pose_gap import keep


class Schedule(unittest.TestCase):
    def test_delivery(self):
        self.assertEqual([i for i in range(1,6) if keep('single',i)],[1,2,4,5])
        self.assertEqual([i for i in range(1,6) if keep('every2',i)],[2,4])
        self.assertEqual([i for i in range(1,6) if keep('long',i)],[1,5])
