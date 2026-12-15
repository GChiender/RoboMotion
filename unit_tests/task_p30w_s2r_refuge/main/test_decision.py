import unittest
from s2r_refuge import verdict

class Decision(unittest.TestCase):
    def setUp(self):
        self.trials=[dict(site='R501',case=c,usable=1,branch='avoid',result='outside') for c in ('clear','plus','minus','right','left')]
    def test_restrict(self):
        self.assertEqual(verdict.gate(self.trials,False),'NO_ROUTE')
        self.assertEqual(verdict.gate(self.trials[:-1],True),'INCOMPLETE')
        self.assertEqual(verdict.gate(self.trials+[self.trials[0]],True),'INCOMPLETE')
        self.trials[2]['site']='R502'
        self.assertEqual(verdict.gate(self.trials,True),'INCOMPLETE')
    def test_priority(self):
        self.assertEqual(verdict.gate(self.trials,True),'OFFLINE_ONLY')
        self.trials[3]['usable']=0
        self.assertEqual(verdict.gate(self.trials,True),'UNMARKED')
        self.trials[2]['usable']=0
        self.assertEqual(verdict.gate(self.trials,True),'LANE')
        self.trials[0]['usable']=0
        self.assertEqual(verdict.gate(self.trials,True),'EMPTY')
