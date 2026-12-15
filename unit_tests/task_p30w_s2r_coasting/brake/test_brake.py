import unittest
import numpy as np
from s2r_coasting import brake_math as b

class Brake(unittest.TestCase):
    def test_passivity(self):
        v=np.linspace(-4,4,321)
        for n in b.GRID:
            f=b.force(v,n)
            self.assertLessEqual((v*f).max(),0)
            self.assertAlmostEqual(f[160],0)
            self.assertLessEqual(max(abs(f)),b.GRID[n][0])
            if n:self.assertLess(abs(f[-1]),abs(f[161]))
        with self.assertRaises(ValueError):b.force(v,-1)
    def test_group(self):
        rows=[dict(series=k,slot=n,**{m:abs(n-3)+1 for m in b.SCORE}) for k in b.DEV for n in b.GRID]
        self.assertEqual(b.choose(rows)[0],3)
        for key in ('D1','D2','D1R','CL3'):
            with self.assertRaises(ValueError):
                b.choose([dict(rows[0],series=key),*rows[1:]])
        with self.assertRaises(ValueError):b.choose(rows[:-1])
    def test_translation(self):
        x=np.array([[0,0],[1,0],[1,0],[1,0.]])
        a=b.residual(x)
        np.testing.assert_allclose(a,b.residual(x+[.234,-.7]))
        self.assertEqual(a[1],0)
        self.assertAlmostEqual(a[0],np.sqrt(3.)/4)
        with self.assertRaises(ValueError):b.residual(x[:3])
    def test_edges(self):
        self.assertEqual(b.switch_slots([0,0,1,1,0,0,1,0]).tolist(),[0,0,0,0,1,1,0,2])
        with self.assertRaises(ValueError):b.switch_slots([1,0])

class Scores(unittest.TestCase):
    def test_stop_continuous(self):
        from s2r_coasting.brake_score import last_quiet
        self.assertIsNone(last_quiet(np.array([.01]*24)))
        self.assertEqual(last_quiet(np.array([.01]*25)),500)
        self.assertIsNone(last_quiet(np.r_[np.zeros(30),.051,np.zeros(24)]))
        self.assertEqual(last_quiet(np.r_[np.zeros(30),.051,np.zeros(25)]),1120)
    def test_guard(self):
        from s2r_coasting.brake_score import eligible
        ms=1000000
        t=np.arange(0,600,20)*ms
        x=np.zeros((len(t),3))
        x[19:,2]=1.
        raw=dict(cmd=x,cmd_t=t)
        self.assertEqual(eligible(raw,t,50*ms,300*ms),'ok')
        self.assertEqual(eligible(raw,t,50*ms,390*ms),'command')
        self.assertEqual(eligible(raw,t,50*ms,1000*ms),'outside')

class VerifyStop(unittest.TestCase):
    def test_base_velocity_required(self):
        from s2r_coasting.brake_score import end_still
        a=np.zeros((25,2))
        w=np.zeros(25)
        self.assertTrue(end_still(w,a))
        a[0,1]=.0101
        self.assertFalse(end_still(w,a))
        self.assertFalse(end_still(w[1:],a[1:]))
        a[0]=0
        w[-1]=-.0501
        self.assertFalse(end_still(w,a))
    def test_single_wheel_lift(self):
        from itertools import combinations
        x=np.random.default_rng(20261212).normal(size=(200,4,2))
        r=b.residual(x)[1]
        candidates=[]
        for group in combinations(range(4),3):
            z=x[:,group,:]
            candidates.append(np.sqrt(np.mean(np.sum((z-z.mean(1,keepdims=True))**2,axis=2),axis=1)))
        np.testing.assert_allclose(r,np.min(candidates,axis=0),atol=1e-12)

class NoFuture(unittest.TestCase):
    def test_future_motion_excluded(self):
        from s2r_coasting.brake_probe import clean_end
        ms=1_000_000
        cmd_t=np.arange(0,6000,40)*ms
        cmd=np.zeros((len(cmd_t),3))
        raw=dict(cmd_t=cmd_t,cmd=cmd)
        self.assertEqual(clean_end(raw,10*ms,10000*ms),5510*ms)
        self.assertEqual(clean_end(raw,10*ms,5010*ms),5010*ms)
        cmd[10,2]=-.6
        self.assertEqual(clean_end(raw,10*ms,5010*ms),400*ms-1)
    def test_force_order(self):
        from s2r_coasting.brake_probe import torque
        t=np.arange(4,dtype=np.int64)*2000000
        u=np.zeros((4,4,6))
        u[:,:,4]=5.
        u[:,:,5]=60.
        u[1:,:,1]=-.1
        q=np.ones((2,4))
        r=torque(t,u,t[1:3]-1,q,q,np.full(4,60.))
        np.testing.assert_array_equal(r,[[-5.]*4,[-5.5]*4])
