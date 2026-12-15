import unittest
import numpy as np
from s2r_rebound.real_math import changed,sealed,crest,yaw_delta,intervene
M=1000000
class Case(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-50,271,2)*M
        self.u=np.zeros((len(self.t),16,6))
        self.i=self.t.searchsorted(32*M)
        self.u[:self.i,-4:,4]=3
        self.u[self.i:,-4:,4]=5
        self.u[:self.i,-4:,1]=1
    def check(self):return changed(self.t,self.u,0,4*M)
    def test_edge(self):self.assertEqual(self.check(),32*M)
    def test_any_wheel(self):
        self.u[self.i,-1,1]=.001
        self.assertRaises(ValueError,self.check)
    def test_all_kd(self):
        self.u[self.i,-2,4]=3
        self.assertRaises(ValueError,self.check)
    def test_nonzero_after(self):
        self.u[self.i+38,-3,1]=.01
        self.assertRaises(ValueError,self.check)
    def test_gap(self):
        self.t[self.i:]+=3*M
        self.assertRaises(ValueError,self.check)
    def test_missing_tail(self):
        self.t=self.t[:self.i+74];self.u=self.u[:len(self.t)]
        self.assertRaises(ValueError,self.check)
    def test_repeat(self):
        self.u[self.i+40,-4:,4]=3
        self.assertRaises(ValueError,self.check)
    def test_backward_clock(self):
        self.t[self.i]=self.t[self.i-1]
        self.assertRaises(ValueError,self.check)
    def test_censor(self):
        c=np.zeros((len(self.t),3))
        c[3:25,0]=1
        c[96:100,2]=.1
        self.assertEqual(sealed(self.t,c,self.t[3],0,140*M),self.t[96])
        self.assertRaises(ValueError,sealed,self.t,c,self.t[3],0,142*M)
    def test_masked_nan(self):
        c=np.zeros((len(self.t),3));c[3:25,0]=1;c[3,1]=np.nan
        self.assertRaises(ValueError,sealed,self.t,c,self.t[3],0,140*M)
    def test_crest(self):
        t=np.arange(0,150,2)*M
        x=np.abs(t/M-40)*.01;x[50]=100
        d=crest(t,x)
        self.assertEqual(d.get("raw_peak"),100)
        self.assertEqual(d.get("peak_ms"),146)
        self.assertAlmostEqual(d.get("increase"),1.04)
    def test_falling(self):
        t=np.arange(0,150,2)*M
        self.assertLess(crest(t,-np.arange(len(t))+80).get('increase',0),0)
    def test_crest_support(self):
        self.assertRaises(ValueError,crest,np.arange(70)*M,np.arange(70))
    def test_negative(self):
        t=np.arange(0,150,2)*M
        self.assertEqual(crest(t,-np.ones(len(t))).get('peak'),1)
    def test_yaw_wrap(self):
        a=np.deg2rad([179,-178])/2
        q=np.c_[np.zeros((2,2)),np.sin(a),np.cos(a)]
        self.assertAlmostEqual(yaw_delta(q),3)
    def test_switch_only(self):
        u=self.u.copy()
        v=intervene(self.t,self.u,32*M,0)
        self.assertTrue((v[self.i:,12:,4]==12).all())
        np.testing.assert_array_equal(v[:self.i],self.u[:self.i])
        np.testing.assert_array_equal(self.u,u)
        np.testing.assert_array_equal(v[:,:12],u[:,:12])
    def test_not_before(self):
        t=self.t+5*M
        v=intervene(t,self.u,32*M,5*M)
        self.assertEqual(v[self.i,-1,4],12)
        self.assertEqual(v[self.i-1,-1,4],3)
