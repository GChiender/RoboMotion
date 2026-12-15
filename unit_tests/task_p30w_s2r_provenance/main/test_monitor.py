import math,unittest
import numpy as np
from s2r_provenance import guard,stereo

C=(6.,6.)
Q=np.array([4.,4.,.5,1.,0.,0.,0.])
def packet(t,local=True,delta=0.):
    k=t if local else t-60
    stream='odometer' if local else 'pair'
    return dict(stream=stream,epoch='survey-v1',seq=k//(20 if local else 40),sample=k,
       generated=k if local else k+40,received=t,error=0 if local else 4,
       data=[4.,4.] if local else stereo.project(C,Q+np.array([delta,0.,0.,0.,0.,0.,0.])))
def trial(n=1400,bias=0.,alter=None):
    gate=guard.Gate(C)
    for t in range(0,n,20):
        p=packet(t)
        r=packet(t,False,bias) if t>=60 and (t-60)%40==0 else None
        if alter:p,r=alter(t,p,r)
        reason=gate.step(t,p,r)
        if reason:return t,reason
    return None,None

class Optics(unittest.TestCase):
    def test_center(self):
        uv=stereo.project(C,Q)
        self.assertGreater(min(uv.ravel()),0)
        self.assertTrue(np.all(uv[0,:,0]>uv[1,:,0]))
        np.testing.assert_allclose(stereo.fit(C,uv),Q[:3],atol=1e-9)
    def test_horizon(self):
        for a in [-3.1,-1.,.25,2.9]:
            v=Q.copy();v[3:]=np.array([math.cos(a/2),.03,.07,math.sin(a/2)])
            v[3:]/=np.linalg.norm(v[3:])
            np.testing.assert_allclose(stereo.fit(C,stereo.project(C,v)),v[:3],atol=1e-9)
    def test_missing_point(self):
        for bad in (np.zeros((2,8,2)),np.full((2,8,2),np.nan),np.zeros((2,7,2)),None):
            with self.assertRaises(ValueError):stereo.fit(C,bad)
    def test_mirrored(self):
        uv=stereo.project(C,Q)
        with self.assertRaises(ValueError):stereo.fit(C,uv[::-1])
    def test_mispaired(self):
        uv=stereo.project(C,Q);uv[0,2,0]+=22
        with self.assertRaises(ValueError):stereo.fit(C,uv)
    def test_occluded(self):
        uv=stereo.project(C,Q);uv[:,0,:]=-1
        with self.assertRaises(ValueError):stereo.fit(C,uv)

class Causal(unittest.TestCase):
    def test_static_data_can_repeat(self):self.assertEqual(trial(),(None,None))
    def test_small_bias(self):self.assertEqual(trial(bias=.002),(None,None))
    def test_sustained(self):self.assertEqual(trial(bias=.003),(1020,'offset'))
    def test_jump(self):self.assertEqual(trial(bias=-.021),(60,'mismatch'))
    def test_no_eye(self):self.assertEqual(trial(alter=lambda t,p,r:(p,None)),(160,'missing_reference'))
    def test_stale(self):self.assertEqual(trial(alter=lambda t,p,r:(p,None if t>60 else r)),(160,'reference_stale'))
    def test_one_clock(self):
        self.assertEqual(trial(alter=lambda t,p,r:({**p,'sample':0},r)),(20,'local_frozen_sample'))
    def test_same_sequence(self):
        self.assertEqual(trial(alter=lambda t,p,r:({**p,'seq':0},r)),(20,'local_duplicate_seq'))
    def test_epoch(self):
        self.assertEqual(trial(alter=lambda t,p,r:(p,{**r,'epoch':'reboot'} if r else None)),(60,'wrong_epoch'))
    def test_alias(self):
        self.assertEqual(trial(alter=lambda t,p,r:(p,{**r,'stream':'odometer'} if r else None)),(60,'wrong_stream'))
    def test_invalid_xy(self):
        self.assertEqual(trial(alter=lambda t,p,r:({**p,'data':[1,float('inf')]},r)),(0,'bad_xy'))
    def test_latch(self):
        g=guard.Gate(C)
        self.assertEqual(g.step(0,None),'local_missing')
        self.assertEqual(g.step(20,packet(20)),'local_missing')
    def test_missing_tick(self):
        g=guard.Gate(C)
        self.assertIsNone(g.step(0,packet(0)))
        self.assertEqual(g.step(40,packet(40)),'clock_gap')
    def test_wrong_generation(self):
        self.assertEqual(trial(alter=lambda t,p,r:({**p,'generated':t+1},r)),(0,'local_causality'))
