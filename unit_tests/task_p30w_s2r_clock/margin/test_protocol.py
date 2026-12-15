import unittest,math
import numpy as np
from s2r_clock import margin_replay as r
from s2r_clock.hold_replay import pose

class Physical(unittest.TestCase):
    def test_reflection(self):
        q=np.array([[1.,2.,.5,.8,0.,0.,.6,.2,.1,0.,.2,.3,.4]])
        s=dict(size=[8.,9.],boxes=[[1.,2.,3.,5.,1.]])
        g=[1.2,2.1,.1]
        p,a,b=r.reflect(q,s,g)
        self.assertEqual(a['boxes'],[[1.,4.,3.,7.,1.]])
        self.assertAlmostEqual(pose(p[0])[2],-pose(q[0])[2])
        self.assertEqual(p[0,1],7.)
        self.assertEqual(p[0,12],-.4)
        self.assertAlmostEqual(b[2],-.1)
        self.assertTrue(np.array_equal(r.reflect(p,a,b)[0],q))
    def test_profiles(self):
        for name in r.PROFILES:
            x=[r.offset(name,i) for i in range(0,30601,20)]
            self.assertEqual(max(map(abs,x))>.6,name in ('plus10','minus10','wave10'))
        self.assertNotEqual(r.offset('jump',25560),r.offset('jump',25660))
