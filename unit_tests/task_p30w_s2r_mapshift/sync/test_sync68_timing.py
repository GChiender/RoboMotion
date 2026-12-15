import unittest
import numpy as np
from s2r_mapshift.sync_math import GRID,quality,gaps,integral,runs,choose,match
M=1000000
class Timing(unittest.TestCase):
    def test_bounds(self):
        a=dict(seq=0,t=5*M,boot=1,unc=M)
        for dt in (90,110):
            self.assertEqual(quality(a,dict(a,seq=1,t=(dt+5)*M)),'ok')
        for dt in (89,111):
            self.assertEqual(quality(a,dict(a,seq=1,t=(dt+5)*M)),'span')
    def test_boot(self):
        a=dict(seq=0,t=5*M,boot=1,unc=M);b=dict(a,seq=1,t=105*M)
        for k,v,r in [('boot',2,'boot'),('unc',M+1,'unc'),('seq',3,'seq')]:
            self.assertEqual(quality(a,dict(b,**{k:v})),r)
    def test_late(self):
        t=np.arange(50)*5*M
        self.assertEqual(gaps(t,t,20*M,120*M),('ok',False))
        h=t.copy();h[5:]+=15*M
        self.assertEqual(gaps(t,h,20*M,120*M),('ok',False))
        h[5:]+=1
        self.assertEqual(gaps(t,h,20*M,120*M),('ok',True))
    def test_drop(self):
        t=np.arange(50)*5*M
        self.assertEqual(gaps(t,t,19*M,120*M)[0],'outside')
        t[4:]+=5*M
        self.assertEqual(gaps(t,t,20*M,120*M)[0],'ok')
        t[4:]+=1
        self.assertEqual(gaps(t,t,20*M,120*M)[0],'imu')
    def test_fraction(self):
        ts=np.arange(0,143,5,dtype=np.int64)*M
        w=np.column_stack([np.ones(len(ts)),ts/1e9,np.zeros(len(ts))])
        a=np.array([10*M,15*M+500000]);b=a+100*M
        off=1797044563202091627
        out=integral(ts+off,w,a+off,b+off)
        np.testing.assert_allclose(out,[[.1,.006,0],[.1,.00655,0]],atol=1e-11)
    def test_clipping(self):
        with self.assertRaises(ValueError):integral(np.array([0,5*M]),np.zeros((2,3)),np.array([-1]),np.array([M]))
    def test_contiguous(self):
        data=[('C',1,2),('C',2,3),('C',4,4),('D',5,5),('D',6,6),('D',7,7)]
        self.assertEqual(runs(data,2),[[0,1],[2],[3,4],[5]])
        self.assertEqual(runs([]),[])
    def test_lag(self):
        for v in (-20,0,12,40):self.assertEqual(choose((GRID-v)**2),v)
    def test_idle(self):
        self.assertIsNone(choose(np.ones(len(GRID))))
    def test_match(self):
        self.assertEqual(match([100,201,301],[110,289],12),[(0,0),(2,1)])
        self.assertEqual(match([100,201,301],[110,289],10),[(0,0)])
