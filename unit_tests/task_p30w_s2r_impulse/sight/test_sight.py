import unittest
import numpy as np
from s2r_impulse.sight import angle,partition,summarize

class Sight(unittest.TestCase):
    def setUp(self):
        self.a=1797070548480003265
        self.t=self.a+np.arange(50,dtype=np.int64)*5_000_000
        self.g=np.ones((50,3))*[.1,-.2,1.25]
        self.b=self.a+121_000_001
    def call(self,lo=None,hi=None):
        return angle(self.t,self.g,np.array([lo if lo!=None else self.a]),np.array([hi if hi!=None else self.b]))
    def test_ns(self):
        np.testing.assert_allclose(self.call()[0],self.g[0]*.121000001,rtol=0,atol=1e-14)
    def test_linear(self):
        seconds=(self.t-self.a)/1.e9
        self.g[:,2]=seconds
        self.assertAlmostEqual(self.call(self.a+3_000_000,self.a+109_000_000)[0,2],(.109**2-.003**2)*.5,places=14)
    def test_boundary(self):
        np.testing.assert_allclose(self.call(hi=self.t[-1])[0],self.g[0]*.245)
        for lo,hi in [(self.a-1,None),(None,self.t[-1]+1),(self.b,None)]:
            with self.assertRaises(ValueError):self.call(lo,hi)
    def test_clock(self):
        for stamp in [self.t.astype(float),np.roll(self.t,1),self.t+np.array([0]*4+[2_000_000]*46)]:
            with self.assertRaises(ValueError):angle(stamp,self.g,np.array([self.a]),np.array([self.b]))
    def test_finite(self):
        self.g[1,1]=np.nan
        with self.assertRaises(ValueError):self.call()
    def test_partition(self):
        self.assertEqual([partition(i*10**6,0,3000*10**6) for i in (-1,0,599,600,2600,3199,3200)],
                         [None,'start','start','cruise','stop','stop',None])
    def test_score(self):
        self.assertEqual(summarize('c','rear',self.g,self.g+[0,0,-2]),dict(clip='c',camera='rear',n=50,
            z_rmse=2.,xy_rmse=0.,xyz_rmse=np.sqrt(4./3.),z_bias=-2.))
    def test_mismatch(self):
        with self.assertRaises(ValueError):summarize('c','rear',self.g,self.g[:-1])

from s2r_impulse.sight_risk import decompose
class Wave(unittest.TestCase):
    def test_constant(self):
        v=decompose(np.ones(4),np.ones(4)*2)
        self.assertEqual((v['bias2'],v['spread2'],v['shape2'],v['corr']),(1.,0.,0.,None))
    def test_scale_shift(self):
        x=np.array([1.,2.,3.,4.])
        v=decompose(x,2*x-2.5)
        self.assertAlmostEqual(v['spread2'],1.25)
        self.assertAlmostEqual(v['bias2']+v['shape2'],0.)
    def test_opposite(self):
        x=np.array([2.,1.,-2.,-1.])
        v=decompose(x,-x)
        self.assertAlmostEqual(v['corr'],-1.)
        self.assertAlmostEqual(v['shape2'],10.)
    def test_bad(self):
        for r in [np.array([2.,3.]),np.array([1.,2.,np.nan])]:
            with self.assertRaises(ValueError):decompose(np.arange(3),r)

from s2r_impulse.sight import series,intervals,evaluate
class Coverage(unittest.TestCase):
    def test_group(self):
        rows=series('D7')
        self.assertEqual(len(rows),205)
        self.assertEqual(len({(r['camera'],r['seq']) for r in rows}),205)
    def test_captured_constant(self):
        key='原地左旋_001'
        rows=series(key)
        t=np.arange(min(r['begin'] for r in rows)-50000000,max(r['end'] for r in rows)+140000000,500000,dtype=np.int64)
        w=np.full((len(t),3),.2)
        for s in evaluate(key,t,w):
            v=np.array([r['rate'] for r in rows if r['camera']==s['camera']])
            self.assertAlmostEqual(s['xyz_rmse'],np.sqrt(np.mean((.2-v)**2)),places=10)
    def test_full_clock(self):
        rows=series('D7')
        t=np.arange(min(r['begin'] for r in rows)-50000000,max(r['end'] for r in rows)+140000000,500000,dtype=np.int64)
        with self.assertRaises(ValueError):intervals('D7',rows,t,np.zeros((len(t)+1,3)))
        with self.assertRaises(ValueError):intervals('D7',rows,np.roll(t,1),np.zeros((len(t),3)))
    def test_labels(self):
        with self.assertRaises(ValueError):series('D6')
        with self.assertRaises(ValueError):intervals('D8',series('D7'),np.arange(5),np.ones((5,3)))
