import numpy as np,unittest
from s2r_dispatch.audit import physical,tracecheck,verdict

class IndependentScoring(unittest.TestCase):
    def test_one_endpoint(self):
        z=np.zeros((26,13))
        z[0,7]=.01002176
        self.assertFalse(physical(z)[-1])
        z[0,7]=.01
        self.assertTrue(physical(z)[-1])
        self.assertFalse(physical(z[:25])[-1])
    def test_late_gyro(self):
        z=np.zeros((26,13));z[-1,12]=.05009
        self.assertFalse(physical(z)[-1])
    def test_interleaved(self):
        ticks=np.arange(-120,220,20)
        ok=np.ones((len(ticks),6),dtype=int)
        ok[:,0]=ticks;ok[:,1]=-999;ok[:,4]=0
        for i,t in enumerate(ticks):
            prev=[u for u in ticks if u%40==0 and u+(20 if u%80 else 60)<=t]
            if prev:ok[i,1]=max(prev)
            else:ok[i,3]=ok[i,5]=0
        self.assertTrue(tracecheck(ok,'normal'))
        ok[-1,1]=220
        self.assertFalse(tracecheck(ok,'normal'))
    def test_partial(self):
        row=dict(case='normal',returned=1,points=3,acks=22,tasks=22,resume=1,unsafe=0,min_clearance=.9,stable=1,
                 issues=0,review=0,unsound=0,bad_restart=0,after_review=0,reason='complete')
        self.assertTrue(verdict(row))
        for k,v in [('acks',21),('returned',0),('issues',1),('after_review',1),('unsound',1),('bad_restart',1)]:
            self.assertFalse(verdict(dict(row,**{k:v})))
