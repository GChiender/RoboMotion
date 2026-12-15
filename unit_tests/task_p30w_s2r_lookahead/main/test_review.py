import unittest
from unittest.mock import patch
from s2r_lookahead import results,decision,split,study,guard

class Review(unittest.TestCase):
    def setUp(self):
        self.rows=[r for r in study.read(study.HERE/'汇总/总表.csv') if r['site']=='U801' and r['branch_id'] in ('split','held_wait')]

    def test_no_shortcut(self):
        self.assertEqual(len(self.rows),16)
        self.assertEqual(results.decision(self.rows),'MOTION_REVIEW')
        for key,reason in [('chosen','INTENT_REVIEW'),('strict_both','BEFORE_ENTRY_REVIEW'),('all_layers_500','SIMULATION_ONLY')]:
            for r in self.rows:r[key]='1'
            self.assertEqual(results.decision(self.rows),reason)
        self.rows[0]['device']='1'
        self.assertEqual(results.decision(self.rows),'INVALID')

    def test_missing_duplicate_cross_site(self):
        self.assertEqual(results.decision(self.rows[:-1]),'INCOMPLETE')
        self.assertEqual(results.decision(self.rows[:-1]+[self.rows[0]]),'INCOMPLETE')
        self.rows[0]['site']='U809'
        self.assertEqual(results.decision(self.rows),'INVALID')

    def test_unverified(self):
        for coords,expected in [([], 'INVALID'),([True,0,0],'INVALID'),([1.8,5.6,float('inf')],'INVALID'),
                                ([1.8,5.6,6],'POSE'),([1.8,6,0],'POSE'),([1.8,5.6,360],'EVIDENCE')]:
            with patch.object(decision,'PIN','wrong'):
                r=decision.dispatch('U801',coords)
            self.assertEqual(r['reason'],expected)
            self.assertFalse(r['device'] or r['authorized'] or r['started'])

    def test_coverage(self):
        _,items=split.scheduled()
        self.assertEqual(len(items),28)
        self.assertEqual(len(set(map(tuple,items))),28)
        for name in study.world.FULL:self.assertEqual(sum(j[0]==name for j in items),7)

    def test_recovery_alone_never_clears(self):
        for t in range(3):
            flags=[True]*3
            flags[t]=False
            st=guard.Stop()
            self.assertFalse(st.sample(0,1.1,*flags,True))
            self.assertFalse(st.sample(20,1.1,True,True,True,False))
            self.assertTrue(st.sample(40,1.1,True,True,True,True))
