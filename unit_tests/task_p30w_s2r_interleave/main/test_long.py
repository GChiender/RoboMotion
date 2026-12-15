import unittest
from s2r_interleave.long_check import episodes, admit
class Long(unittest.TestCase):
    def test_consecutive(self):
        rows=[dict(late=int(k in (0,1,4,6,7)),seq=7+k,deadline_ns=1_000_000*(k+10),slack_ns=-k-1 if k in (0,1,4,6,7) else 0) for k in range(8)]
        b=episodes(rows)
        self.assertEqual([(r['start'],r['end'],r['count'],r['worst_ns']) for r in b],[(7,8,2,2),(11,11,1,5),(13,14,2,8)])
        self.assertEqual(episodes([]),[])
    def test_holding(self):
        p={'state':'PROPOSED','order':['V702'],'profile':'overlap15','deferred':['V708']}
        good={'arm':'overlap15','count':8074,'late':0,'different':0,'verified':True}
        self.assertEqual(admit(p,good)['state'],'PROPOSED')
        for key,bad in [('arm','serial10'),('different',1),('count',8073),('late',1),('verified',False)]:
            q=admit(p,{**good,key:bad})
            self.assertEqual((q['state'],q['order'],q['deferred']),('REVIEW',[],['V702','V708']))
        self.assertEqual(p['order'],['V702'])
