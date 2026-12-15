"""Test historical diagnostics without access to hardware or new sessions."""
import unittest

import numpy as np
import cutoff_audit as ca


def dummy():
    x=np.zeros((10,16,7))
    x[:,:,3:6]=np.tile([[80,9,150]]*3+[[0,5,60]],(4,1))
    x[:,:,6]=np.arange(10)[:,None]
    return x


class Cutoff(unittest.TestCase):
    def test_signature(self):
        x=dummy()
        x[1,np.arange(16)%4!=3,5]=110
        x[1,3::4,4]=3
        x[2,3,1]=.001
        x[3,12,5]=110
        x[4,7,4]=3
        x[5,2,3]=500
        np.testing.assert_array_equal(ca.signature(x),[0,1,-1,-1,-1,-1,0,0,0,0])

    def test_bracket(self):
        t=np.arange(10)*2*ca.MS+1
        x=dummy()
        x[8:,3::4,4]=3
        x[8:,np.arange(16)%4!=3,5]=110
        r=ca.span(t,t,x,t[2],t[8])
        self.assertEqual((r['n'],r['stand'],r['walk'],r['unknown']),(6,6,0,0))
        self.assertTrue(r['covered'])

    def test_misleading_intervals(self):
        for kind in ('start','end','heartbeat','host_gap','device_gap','bad_heart','hidden_gap'):
            with self.subTest(kind=kind):
                t=np.arange(10)*2*ca.MS+1
                h=t.copy()
                x=dummy()
                a,b=t[1],t[8]
                if kind=='start': a-=10*ca.MS
                if kind=='end': b+=10*ca.MS
                if kind=='heartbeat': x[5:,:,6]+=1
                if kind=='host_gap': h[4:]+=20*ca.MS
                if kind=='device_gap': t[4:]+=4*ca.MS
                if kind=='bad_heart': x[5,10,6]=.1
                if kind=='hidden_gap': h[1:]+=20*ca.MS
                r=ca.span(t,h,x,a,b)
                self.assertEqual(r.get('covered'),False)

    def test_ruckig_first_and_last(self):
        v=np.zeros((40,3))
        v[:20,2]=-.18
        z=ca.smooth(v)
        np.testing.assert_allclose(z[[0,1,14,15,19,20,21,22,39],2],
            [-.0015,-.006,-.223358477,-.229849043,-.234,-.2325,-.228,-.2205,0],atol=3e-7,rtol=0)

    def test_candidates(self):
        v=np.array([[0,0,.0851],[0,.2118,0],[0,.22745,0],[.17,.17,0]])
        r=ca.rules(v)
        self.assertEqual(r.get('norm2',[]).tolist() if 'norm2' in r else [],[False,False,True,True])
        self.assertEqual(r['yaw2'].tolist(),[False]*4)
        self.assertEqual(r['max2'].tolist(),[False,False,True,False])
        self.assertEqual(r['magnitude'].tolist(),[True]*4)

class Alignment(unittest.TestCase):
    def test_policy_changes_without_time_lookahead(self):
        ts=np.arange(1,201,2,dtype=np.int64)*ca.MS
        x=np.tile(dummy(),(10,1,1))
        x[:,0,0]=np.arange(len(ts))//10
        ct=np.arange(0,200,20,dtype=np.int64)*ca.MS+2000
        vel=np.zeros((len(ct),3))
        vel[3:,2]=.18
        ticks,indices=ca.clock(ts,x,ct)
        self.assertEqual((ticks[0],ticks[3]),(21*ca.MS,51*ca.MS))
        np.testing.assert_array_equal(indices[:5],[1,1,2,2,3])
        self.assertTrue((ct[indices]<=ticks).all())

    def test_unknown_before_motion_is_not_walk(self):
        obs=np.array([-1,-1,0,0,1,1,0,0])
        self.assertEqual(ca.edges(obs).tolist(),[4,6])

class WheelMarkers(unittest.TestCase):
    def test_stand_auxiliary_effort(self):
        x=dummy()
        x[0,11,2]=.012
        x[1,11,0]=.1
        self.assertEqual(ca.signature(x)[0],0)
        self.assertEqual(ca.signature(x)[1],-1)
        x[0,11,1]=.1
        self.assertEqual(ca.signature(x)[0],-1)
