import unittest
from s2r_transfer.pose import CASES
from s2r_transfer.pose_sim import survey


class Suite(unittest.TestCase):
    def test_jobs(self):
        self.assertEqual(36, len(survey()))
        self.assertEqual([(f'P{i}', 'zero') for i in range(37,43)],survey()[:6])
        self.assertEqual(set(survey()),{(f'P{i}', k) for k in CASES for i in range(37,43)})
