import unittest
import numpy as np
from s2r_frameguard.motion import stretch,rank,detect,FIT,LEVELS,FIELDS

class MotionTests(unittest.TestCase):
    def setUp(self):
        self.base=np.array([[2.,.01,.05],[.01,5.,-.04],[.05,-.04,6.]])
        self.rows=[dict(clip=c,pct=p,**{k:1. for k in FIELDS}) for c in FIT for p in LEVELS]
    def test_M1_polar(self):
        for p in LEVELS:
            x=stretch(self.base,p)
            self.assertAlmostEqual(x[2,2],6*(1+p*.01))
            self.assertAlmostEqual(x[0,2],.05*np.sqrt(1+p*.01))
            self.assertAlmostEqual(x[1,1]+x[0,0]-x[2,2],1.)
    def test_M1_constant_mass(self):
        i=stretch(self.base,10,'long')
        self.assertAlmostEqual(i[0,0],2.)
        self.assertAlmostEqual(i[2,2],6.6)
    def test_M1_invalid(self):
        for tensor in (np.eye(2),np.diag([1.,1.,4.]),self.base*np.nan):
            with self.assertRaises(ValueError):stretch(tensor,5)
    def test_M2_leak(self):
        with self.assertRaises(ValueError):rank(self.rows+[dict(self.rows[0],clip='D7')])
        with self.assertRaises(ValueError):rank(self.rows[1:])
    def test_M2_weight(self):
        for x in self.rows:
            if x['pct']==2:x[FIELDS[0]]=.5
        self.assertEqual(rank(self.rows)[0]['pct'],2)
        self.assertAlmostEqual(rank(self.rows)[0]['score'],5.5/6)
    def test_M3_start(self):
        t=np.arange(-1,8,dtype=np.int64)*5_000_000
        v=np.array([0,.5,.5,.4,.5,.5,.5,0,0])
        self.assertEqual(detect(t,v,0,1,'on'),(10.,15.,25.))
        self.assertIsNone(detect(t,v,0,-1,'on'))
    def test_M3_stop(self):
        t=np.arange(-1,8,dtype=np.int64)*5_000_000
        v=np.array([.8,.8,.4,-.2,.0,.0,.0,.0,.0])
        self.assertEqual(detect(t,v,0,1,'off'),(5.,10.,20.))
        self.assertEqual(detect(t,v,0,1,'rest'),(10.,15.,35.))
    def test_M3_gap(self):
        t=np.array([-5,0,5,20])*1_000_000
        with self.assertRaises(ValueError):detect(t,np.ones(4),0,1,'on')
