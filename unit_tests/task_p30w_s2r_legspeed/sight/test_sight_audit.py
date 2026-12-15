import unittest
import numpy as np
from s2r_legspeed.sight_audit import decide, exposure, support, overlap

class Recheck(unittest.TestCase):
    def test_clock(self):
        ms=np.tile(np.arange(4)[:,None]*100,(1,4))
        r=np.zeros((4,4,2,360),bool)
        r[1,0,1,0]=r[1,3,1,1]=True
        r[2,3,1,0:2]=True
        self.assertEqual(decide(ms,r)[:2],('occupied',240))
        ms[1,3]=0
        self.assertEqual(decide(ms,r)[:2],('stale',140))
        ms[1,3]=-1;r[1,3,1]=False;r[1,3,0]=True
        self.assertEqual(decide(ms,r)[:2],('missing',140))
        r[1,3,0,10]=False
        with self.assertRaises(ValueError):decide(ms,r)

    def test_recovery(self):
        m=np.tile(np.arange(6)[:,None]*100,(1,4))
        r=np.zeros((6,4,2,360),bool)
        for c in ('common_low','missing_low','stale','blind_low','silent_low'):
            t,x=exposure(c,2,m,r)
            self.assertEqual(x.shape,r.shape)
            self.assertEqual(t.shape,m.shape)
            self.assertEqual(int(t[2,3]),{'missing_low':-1,'stale':100}.get(c,200))
            self.assertEqual(int(t[3,3]),300)
        self.assertFalse(r.any())

    def test_aperture(self):
        a=np.zeros((2,360),bool)
        a[1,[290,291]]=True
        self.assertEqual(support(a,60,60),'clear')
        self.assertEqual(support(a,75),'uncertain')
        self.assertEqual(support(a,90),'occupied')
        a[0,0]=True
        self.assertEqual(support(a,75),'uncertain')
        self.assertEqual(support(a,90),'uncertain')
        self.assertEqual(support(a,50),'uncertain')

    def test_overlap(self):
        scene={'boxes':[],'size':[4.,4.]}
        path=np.array([[1.,2.,0.],[1.1,2.,0.],[1.2,2.,0.],[1.4,2.,0.]])
        extra=[[1.65,1.92,1.75,2.08,.2]]
        self.assertEqual(overlap(scene,extra,path),(20,40))
        self.assertEqual(overlap(scene,[],path),(60,None))

    def test_shortened_coverage(self):
        m=np.tile(np.arange(3)[:,None]*100,(1,4))
        r=np.zeros((3,4,2,360),bool)
        r[1,3,0,294:300]=True
        r[1,3,1,300]=True
        self.assertEqual(decide(m,r)[:2],('uncertain',140))
