from s2r_contactfit import audit,grid
import unittest
class Audit(unittest.TestCase):
    def test_reject(self):
        for k in ['steps','signed','trace','reason']:
            x=dict(matching=True,offline=True,mode='gpt',arm='base',summary={k:3})
            with self.assertRaises(ValueError):audit.evidence(x,{k:'4'})
    def test_score(self):
        rows=[dict(batch=batch,event=e,score=v,param=par) for batch,events in
              [('D1',[1,2]),('D2',[3,4])] for e in events
              for par,v in [('a',1 if batch=='D1' else .8),('b',.5 if batch=='D1' else .9)]]
        self.assertEqual(grid.select(rows,'D1'),'a')
        self.assertEqual(grid.select(rows,'D2'),'b')
        for bad in [rows[:-1],rows+[rows[0]],[]]:
            with self.assertRaises(ValueError):grid.select(bad,'D2')
        rows[0]['score']=float('nan')
        with self.assertRaises(ValueError):grid.select(rows,'D2')
