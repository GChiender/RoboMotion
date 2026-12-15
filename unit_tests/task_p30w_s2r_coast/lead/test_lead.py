import math
import unittest
from s2r_coast import lead


class Check(unittest.TestCase):
    def test_original(self):
        self.assertEqual(lead.position(None,1000,0.,'fixed'),None)

    def test_uniform(self):
        anchor = [1.8,5.6,0.]
        self.assertIsNone(lead.position(anchor,-1,.2,'fixed'))
        self.assertAlmostEqual(lead.position(anchor,0,.2,'fixed')[1],4.25)
        self.assertAlmostEqual(lead.position(anchor,6750,.2,'fixed')[1],5.6)
        self.assertAlmostEqual(lead.position(anchor,13500,.2,'fixed')[1],6.95)
        self.assertIsNone(lead.position(anchor,13501,.2,'fixed'))

    def test_ramp(self):
        h = [2.,3.,math.pi/2]
        self.assertAlmostEqual(lead.position(h,2250,.2,'ramp')[0],2.9)
        self.assertAlmostEqual(lead.position(h,2850,.2,'ramp')[0],2.6)
        self.assertAlmostEqual(lead.position(h,2850,.2,'ramp',-1)[0],1.4)

    def test_independent_projection(self):
        from s2r_coast import lead_score
        import numpy as np
        for side in (1,-1):
            for mode in ('fixed','ramp'):
                p=np.tile([0.,0.,0.,1.,0.,0.,0.],(32001,1))
                c=dict(at=1400,start=6704,side=side,lead=mode,velocity=.3,anchor=[1.8,5.6,1.47])
                x,y,live,*_=lead_score.geometry(p,c)
                for i in range(0,len(p),31):
                    pt=lead.position(c['anchor'],i*.5-8104,.3,mode,side)
                    self.assertEqual(pt is not None,live[i])
                    if pt:
                        self.assertLess(math.dist(pt,[x[i],y[i]]),1.e-9)

    def test_standstill(self):
        import numpy as np
        from s2r_coast.lead_score import stable
        q=np.ones(50,dtype=bool)
        self.assertEqual(stable(q,200),700)
        q[33]=False
        self.assertIsNone(stable(q,200))

    def test_matrix(self):
        jobs=lead.design()
        self.assertEqual(len({j['trial'] for j in jobs}),128)
        self.assertEqual(len([j for j in jobs if j['profile']=='ramp']),24)
        self.assertEqual(len([j for j in jobs if j['profile']=='original']),8)
        self.assertEqual({j['side'] for j in jobs},{-1,1})

    def test_corrupt(self):
        import numpy as np
        from pathlib import Path
        from s2r_coast import lead_check
        src=Path(__file__).parent/'正式'
        row=lead_check.load(src/'短窗.csv')[-1]
        with np.load(src/'时序.npz') as z:
            a=z[row['trial']]
        lead_check.verify_series(row,a)
        for col in (0,7,9,12,15,21):
            bad=a.copy()
            bad[0,col]+=700
            with self.assertRaises(ValueError):
                lead_check.verify_series(row,bad)
