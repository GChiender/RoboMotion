import unittest
from unittest.mock import patch
from s2r_passage import decision
from s2r_passage.verdict import gate
from s2r_passage.study import scenarios


class Dispatch(unittest.TestCase):
    def test_offline(self):
        rows=[dict(site='R501',route='avoid',kind='avoid_'+name,usable='1') for name,*_ in scenarios('avoid')]
        self.assertEqual(gate(rows,True),'OFFLINE_ONLY')
        self.assertEqual(gate(rows[:-1],True),'INCOMPLETE')
        self.assertEqual(gate(rows[1:]+[rows[-1]],True),'INCOMPLETE')
        rows[1]['usable']=0
        self.assertEqual(gate(rows,True),'LANE')
        self.assertEqual(gate(rows,False),'NO_ROUTE')

    def test_evidence(self):
        for site,reason in [('R501','UNMARKED'),('R503','LANE'),('R532','NO_ROUTE'),('../','UNKNOWN')]:
            self.assertEqual(decision.review(site),dict(site=site,reason=reason,started=False,device=False,result='REVIEW'))

    def test_changed_file(self):
        with patch.dict(decision.PINS,{'核验/任务.csv':'0'*64}):
            self.assertEqual(decision.review('R501')['reason'],'EVIDENCE')
