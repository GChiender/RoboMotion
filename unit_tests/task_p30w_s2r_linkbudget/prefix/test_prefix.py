import unittest
import numpy as np
from s2r_linkbudget import prefix as p

class PrefixTest(unittest.TestCase):
    def test_p1_clock_clamp(self):
        plan=np.array([20,30,40,50])*1_000_000
        prev=np.array([8500,20005,31150,40017])*1000
        self.assertEqual(p.nominal_delta(plan,prev,'tracking').tolist(),[-1000000,5000,1000000,17000])
        self.assertEqual(p.nominal_delta(plan,prev,'fixed').tolist(),[0]*4)
    def test_p2_strict_prior(self):
        stamps=np.array([1000,2000,3000,4000])
        self.assertEqual(p.take(stamps,np.array([3000,3001]),1,3000).tolist(),[0,1])
        plan=np.array([20,30])*p.MS
        with self.assertRaises(ValueError):p.nominal_delta(plan,np.array([10,30])*p.MS,'tracking')
    def test_p3_invalid(self):
        with self.assertRaises(ValueError):p.take(np.array([1,0]),np.array([8000]),1,8000)
        with self.assertRaises(ValueError):p.take(np.array([2]),np.array([9000]),1,4000)
        with self.assertRaises(ValueError):p.take(np.array([20000]),np.array([9000]),1,4000)
        with self.assertRaises(ValueError):p.nominal_delta(np.array([0,11])*p.MS,np.array([-10,1])*p.MS,'fixed')
    def rows(self):
        return [dict(clip=k,model=m,lag_us=t,hits=5,n=8,ok=1) for k in p.FIT for m,t in p.PANEL]
    def test_p4_no_d(self):
        rows=self.rows()
        rows[0]['clip']='D12'
        with self.assertRaises(ValueError):p.select(rows)
        with self.assertRaises(ValueError):p.select(self.rows(),['D12'])
    def test_p5_tie(self):
        rows=self.rows()
        self.assertEqual(p.select(rows)[:2],[p.BASE,('fixed',1450)])
        for r in rows:r['hits']+=int(r['model']=='fixed' and abs(r['lag_us']-1450)==25)
        self.assertEqual(p.select(rows),[('fixed',1425),('fixed',1475)])
    def test_p6_bad_pairing(self):
        rows=self.rows()
        rows[0].update(hits=0,ok=0)
        self.assertNotIn(p.BASE,p.select(rows))
        with self.assertRaises(ValueError):p.select(rows[1:])
        rows[0].update(ok=1,n=7)
        with self.assertRaises(ValueError):p.select(rows)
