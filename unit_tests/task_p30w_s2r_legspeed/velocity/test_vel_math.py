import unittest
import numpy as np
from s2r_legspeed.vel_math import integrated,usable,scores,fit,predict,duration,GRID,MS
class A(unittest.TestCase):
    def setUp(self):
        self.t=1797041096069370951+np.arange(256)*2*MS
        self.v=(np.arange(256.)*2)[:,None]
    def test_affine(self):
        z=integrated(self.t,self.v)
        for i,k in enumerate(GRID):np.testing.assert_allclose(z[i,10:-10,0],.5*(self.v[10:-10,0]+k)**2)
    def test_board(self):
        self.t[1::2]+=500000
        v=(self.t-self.t[0])[:,None]/MS
        z=integrated(self.t,v)
        for i,k in enumerate(GRID):np.testing.assert_allclose(z[i,10:-10,0],.5*(v[10:-10,0]+k)**2)
    def test_clock(self):
        self.t[4]=self.t[3]
        with self.assertRaises(ValueError):integrated(self.t,self.v)
    def test_missing(self):
        self.t[5:]+=3*MS
        with self.assertRaises(ValueError):integrated(self.t,self.v)
    def test_wrong(self):
        with self.assertRaises(ValueError):integrated(self.t,self.v[:-1])
    def test_nan(self):
        self.v[2]=np.nan
        with self.assertRaises(ValueError):integrated(self.t,self.v)
    def cuts(self):
        return usable(self.t,self.v*0,self.v<0,10)
    def test_edge(self):
        i,j,m,r=self.cuts()
        self.assertEqual((i[0],j[-1]),(4,251))
        self.assertTrue(m.all() and r.all())
    def test_repeat(self):
        i,j,m,r=usable(self.t,self.v*0,self.v==20,10)
        self.assertTrue(m.all())
        self.assertFalse(r[i==14].item())
        self.assertTrue(r[i==15].item())
    def test_sat(self):
        i,j,m,r=usable(self.t,self.v*.25,self.v==20,10)
        self.assertTrue(m[i==10].item())
        self.assertFalse(m[i==11].item())
    def test_wrap(self):
        q=np.zeros_like(self.v)
        q[20:]=5.
        i,j,m,r=usable(self.t,q,self.v<0,10)
        self.assertFalse(m[i==18].item())
    def test_short(self):
        with self.assertRaises(ValueError):usable(self.t[:10],self.v[:10],self.v[:10]<0,10)
    def test_units(self):
        self.assertEqual(duration(self.t,1,4),6.)
class Axis(unittest.TestCase):
    def setUp(self):
        self.n=201
        self.z=np.sin(np.arange(self.n)/10.)
        self.a=np.cos(np.arange(self.n)/10.)*.04
        self.y=.97*self.z+2*self.a
        self.c=self.z[None,:]+GRID[:,None]*self.a[None,:]
        self.dt=np.full(self.n,20.)
    def test_pair(self):
        b=fit(self.y,self.z,self.a)
        self.assertAlmostEqual(b['s'],.97)
        self.assertAlmostEqual(b['tau_ms'],2/.97)
    def test_rank(self):
        b=fit(self.y,self.z,self.z)
        self.assertIsNone(b['s'])
    def calc(self,n=201):
        return scores(self.y[:n],self.c[:,:n],self.a[:n],self.dt[:n],False)[0]
    def test_delay(self):
        self.assertEqual(self.calc()['delay_ms'],2.)
    def test_miss(self):
        self.assertEqual(self.calc(40)['status'],'short')
    def test_static(self):
        self.y*=.01
        self.assertEqual(self.calc()['status'],'slow')
    def test_flat(self):
        self.a*=.01
        self.assertEqual(self.calc()['status'],'flat')
    def test_uncertain(self):
        self.y=self.z+2*self.a
        x=self.calc()
        self.assertLessEqual(x['lo'],2.)
        self.assertGreaterEqual(x['hi'],2.)
    def test_bound(self):
        self.y=self.z+11*self.a
        self.assertEqual(self.calc()['status'],'grid_edge')
    def test_empty(self):
        self.assertEqual(self.calc(0)['status'],'short')
    def test_frozen(self):
        b=dict(s=.97,tau_ms=2/.97,delay_ms=2.,unit_ms=2.)
        scores_=predict(self.y,self.c,self.a,b)
        self.assertAlmostEqual(scores_['joint_model'],0.)
        self.assertLess(scores_['shift_only'],scores_['zero'])
