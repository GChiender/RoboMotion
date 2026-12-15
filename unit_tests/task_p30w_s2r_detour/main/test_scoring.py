import math
import numpy as np
from unittest import TestCase
from s2r_detour import approach,score,replay


class Physical(TestCase):
    def test_independent_geometry(self):
        t=np.arange(0.,14000.,.5)
        c=dict(side=1,distance=.708,at=1600,start=4000,anchor=(1.258,4.1,.603),target=True,kind='sudden')
        x,y,on=score.truth(c,t-c['at'])
        self.assertEqual(on.sum(),9360)
        for i in range(0,len(t),7):
            p=approach.cross(c,True,t[i]-c['at'])
            self.assertEqual(bool(on[i]),p is not None)
            if p:self.assertLess(math.dist(p,(x[i],y[i])),1e-10)

    def test_clearance(self):
        q=np.array([[3.,3.],[4.,3.]])
        self.assertAlmostEqual(score.clearance([[0,0,2,2,1]],q),math.sqrt(2))
        self.assertEqual(score.clearance([[3,3,5,5,1]],q),0.)

    def test_acceptance(self):
        self.assertTrue(score.budget(0,0,0,1,1))
        self.assertTrue(score.budget(2,1,0,1,1))
        for values in ((2,0,0,1,1),(0,0,1,1,1),(0,0,0,0,1),(0,0,0,1,0)):
            self.assertFalse(score.budget(*values))

    def test_selection(self):
        self.assertEqual(replay.select('N411','front','matched'),['N411','front_matched','lookout'])
        for spec in [('N411','front','clear'),('N411','pass','matched'),('N419','avoid','clear'),('../','front','matched')]:
            with self.assertRaises(ValueError):replay.select(*spec)
