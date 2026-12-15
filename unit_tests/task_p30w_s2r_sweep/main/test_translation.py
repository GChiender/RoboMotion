import unittest
from unittest.mock import patch
from s2r_sweep import study
from s2r_blind import extension


class Integration(unittest.TestCase):
    def test_cap_inside_actual_loop(self):
        def execute(arg):
            v=extension.entry.limit('slow',[1.85,5.56],study.HOME,[.12,.16,.52])
            self.assertAlmostEqual(v[0],.06)
            self.assertAlmostEqual(v[1],.08)
            self.assertEqual(v[2],.52)
        with patch.object(study.base,'job',extension.job),patch.object(extension,'BASE_JOB',execute):
            study.job((None,None,{'home':study.HOME}))
