import unittest
from s2r_mission import recover_run as r

class TestExperiment(unittest.TestCase):
    def test_tip(self):
        self.assertEqual(r.inject(3.,500,200),3.0002)
        self.assertEqual(r.inject(3.,1500,200),2.9998)
        self.assertEqual(r.inject(3.,500,0),3.)
    def test_pairs(self):
        tasks=r.jobs()
        self.assertEqual(len(set(tasks)),41)
        for v in ['restamp','cofreeze']:
            for s in ['P04','P42']:
                for d in ['fit1','sr9']:
                    for a in [0,200]:
                        self.assertIn(('meter',v,a,s,d),tasks)
                        self.assertIn(('baseline',v,a,s,d),tasks)
                        if v=='cofreeze':self.assertIn(('shared',v,a,s,d),tasks)
