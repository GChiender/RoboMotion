import unittest
import numpy as np
from s2r_still.brake import Filter

class Brake(unittest.TestCase):
    def test_only_legs_during_zero_rear(self):
        flt=Filter('rate3')
        a=np.arange(96,dtype=float).reshape(16,6)
        b=a.copy();b[:12,0]+=.04
        z=np.zeros(3)
        for _ in range(40):
            self.assertIs(flt.step(True,z,a),a)
        y=flt.step(True,z,b)
        self.assertAlmostEqual(y[0,0],.003)
        np.testing.assert_array_equal(y[12:],b[12:])
        np.testing.assert_array_equal(y[:,1:],b[:,1:])
        self.assertEqual(b[0,0],.04)
        self.assertIs(flt.step(True,np.ones(3),b),b)
        self.assertIs(flt.step(True,z,a),a)
        self.assertIs(flt.step(False,z,b),b)
    def test_reset_and_time_bound(self):
        flt=Filter('rate3')
        a=np.zeros((16,6));b=np.ones((16,6));z=np.zeros(3)
        for i in range(200):
            raw=b if i%2 else a
            out=flt.step(True,z,raw)
            if i>=141:self.assertIs(raw,out)
        self.assertIs(flt.step(False,z,b),b)
        self.assertIs(flt.step(True,z,a),a)
        with self.assertRaises(ValueError):Filter('undefined')
        with self.assertRaises(ValueError):flt.step(True,np.full(3,np.nan),a)
    def test_short_lead(self):
        f=Filter('lead1')
        a=np.ones((16,6));b=np.ones((16,6));b[:12,0]+=.1
        for j in range(40):
            self.assertIs(f.step(True,np.zeros(3),a),a)
        c=f.step(True,np.zeros(3),b)
        self.assertAlmostEqual(c[0,0],1.112)
        np.testing.assert_array_equal(f.step(True,np.zeros(3),b),b)
    def test_reconstruct_independent(self):
        from s2r_still.brake import reconstruct
        from unittest.mock import patch
        rng=np.random.default_rng(7)
        y=rng.normal(size=(500,16,6));x=y.copy()
        h=np.ones(len(y),dtype=bool)
        h[80:87]=False
        cmd=np.zeros((len(y),3));cmd[213,1]=.2
        f=Filter()
        actual=np.stack([f.step(hold,c,u) for hold,c,u in zip(h,cmd,y)])
        with patch.object(Filter,'step',side_effect=AssertionError('not independent')):
            other=reconstruct(h,cmd,x[:,:12,0])
        np.testing.assert_array_equal(actual[:,:12,0],other)
        np.testing.assert_array_equal(actual[:,:,1:],x[:,:,1:])
        np.testing.assert_array_equal(actual[:,12:],x[:,12:])
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(actual[80:111],y[80:111])
        np.testing.assert_array_equal(actual[213:238],y[213:238])
        for a in [0,87,214]:
            np.testing.assert_array_equal(actual[a:a+24],y[a:a+24])
            self.assertFalse(np.array_equal(actual[a+24],y[a+24]))
        np.testing.assert_array_equal(actual[354:],y[354:])
    def test_integer_and_fill_zero(self):
        a=np.zeros((16,6),dtype=int);b=np.ones_like(a)
        z=np.zeros(3)
        f=Filter()
        for i in range(24):f.step(True,z,a)
        self.assertAlmostEqual(f.step(True,z,b)[0,0],1.024)
    def test_ramp_and_gain(self):
        from s2r_still.brake import reconstruct
        seq=np.repeat((np.arange(142)*.001)[:,None],12,axis=1)
        y=reconstruct(np.ones(len(seq)),np.zeros((len(seq),3)),seq)
        inc=np.array([.006]*8+[.001]*4)
        for i,r in [(23,0),(24,1),(100,1),(120,.5),(139,.025),(140,0)]:
            np.testing.assert_allclose(y[i]-seq[i],inc*r,rtol=0,atol=1e-12)
        with self.assertRaises(ValueError):reconstruct([True],np.zeros((1,3)),seq)
        with self.assertRaises(ValueError):reconstruct([True],np.zeros((1,3)),np.full((1,12),np.nan))
    def test_reconstruct_formal_profiles(self):
        from s2r_still.brake import reconstruct
        rng=np.random.default_rng(48)
        hold=np.ones(320,bool);hold[150]=False
        cmd=np.zeros((320,3))
        mit=rng.normal(scale=.003,size=(320,16,6))
        for arm in ('base','prox6_1','prox6_0','prox6_2','shape8_1_24'):
            actor=Filter(arm)
            y=np.stack([actor.step(h,c,m)[:12,0] for h,c,m in zip(hold,cmd,mit)])
            np.testing.assert_array_equal(y,reconstruct(hold,cmd,mit[:,:12,0],arm))
