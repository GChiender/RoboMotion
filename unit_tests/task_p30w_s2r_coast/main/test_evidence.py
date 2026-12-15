import unittest
from s2r_coast import audit,provenance

class Evidence(unittest.TestCase):
    def test_baseline(self):
        item=dict(batch='straight',triggers=1,first=218,trigger=216,step=11)
        trial=audit.applied(item)
        self.assertEqual([trial[k] for k in ('triggers','first','trigger','step')],[0,-1,-1,-1])
        self.assertEqual([trial['possible_first'],trial['possible_trigger']],[218,216])
        self.assertEqual(item['first'],218)
        self.assertEqual(audit.applied(dict(item,batch='pulse'))['first'],218)
    def test_paths(self):
        ids=provenance.sources()
        self.assertIn('Tools/p30w_motion/s2r_sweep/study.py',ids)
        self.assertIn('Tools/p30w_motion/s2r_coast/study.py',ids)
        self.assertEqual(len(ids),8)
