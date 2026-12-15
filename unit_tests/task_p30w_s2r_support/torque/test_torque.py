import unittest
import numpy as np
from s2r_support.torque import freshness

class TestTorque(unittest.TestCase):
    def test_leg_hold_uses_only_q_dq(self):
        x=np.zeros((6,16,2))
        x[1:5,0,1]=1.
        x[5:,0,1]=4.
        x[:,3,1]=np.arange(6)
        src,age=freshness(x)
        self.assertEqual(src.tolist(),[0,1,1,1,1,5])
        self.assertEqual(age.tolist(),[1,1,1,1,1,4])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            freshness(np.zeros((10,16,3)))

    def test_selection_forbids_using_later_samples(self):
        from s2r_support.torque import choose
        grid={(0,0,0):np.array([4.,8.]),(5000000,0,0):np.array([4.,12.]),
              (5000000,-1,0):np.array([4.,3.]),(5000000,0,1):np.array([1.,3.])}
        self.assertEqual(choose(grid,True),[(5000000,0,0),(5000000,-1,0)])
        self.assertEqual(choose(grid,False)[0],(5000000,0,1))

    def test_shifts_pd_explicit_clip(self):
        from s2r_support.torque import predict
        u=np.zeros((4,16,7))
        u[:,:,0]=2.
        u[:,:,1]=1.
        u[:,:,2]=3.
        u[:,:,3]=4.
        u[:,:,4]=5.
        u[:,:,5]=6.
        x=np.zeros((6,16,2))
        x[:,:,0]=np.arange(6)[:,None]
        x[:,:,1]=1.
        # q sampled one step back, dq at current step, limit then report scale.
        z=predict(u,x,np.array([1,2,3,4]),-1,0)
        np.testing.assert_array_equal(z[:,0],[6,6,3,-1])
        np.testing.assert_array_equal(z[:,3],[3,3,1.5,-.5])

    def test_mit_and_position_independent(self):
        from s2r_support.torque import surface,predict,index
        times=np.arange(90,dtype=np.int64)*2_000_000
        rng=np.random.default_rng(134)
        x=rng.normal(size=(90,16,3))
        u=rng.normal(size=(90,16,7))
        u[:,:,5]=100
        t=times[64:]
        r=dict(t=t,state=x,e=x[64:,:,2],x=times,u=u)
        for limit in (100.,.5):
            u[:,:,5]=limit
            grid=surface(r)
            for k in [(5000000,2,-3),(0,0,0),(6000000,1,3)]:
                lag,q,v=k
                y=predict(u[index(times,t[:-3],lag)],x,np.arange(64,87),q,v)
                np.testing.assert_allclose(grid[k],np.sum((y-r['e'][:-3])**2,axis=0),rtol=1e-11)

    def test_no_future_silent_wrap(self):
        from s2r_support.torque import predict
        with self.assertRaises(ValueError):
            predict(np.zeros((3,16,7)),np.zeros((5,16,2)),np.array([0,1,2]),-1,0)

    def test_fit_forbids_d(self):
        from s2r_support.torque import fit_history
        with self.assertRaises(ValueError):
            fit_history([dict(key='D12')])

    def test_stream_never_reads_next_packet(self):
        from s2r_support.torque_audit import stream
        times=np.arange(100,dtype=np.int64)*2000000
        rng=np.random.default_rng(100)
        xv=rng.normal(size=(100,16,2))
        u=rng.normal(size=(100,16,6))
        u[:,:,5]=100.
        beta=dict(leg=[1.]+[0.]*7,wheel=[1.]+[0.]*7)
        # Last feedback sample at 198 ms can only depend on targets up to 193 ms.
        g=stream(times,xv,times,u,beta)
        self.assertEqual(g.shape,(36,16))
        u[-3:,:,:]=0.
        np.testing.assert_array_equal(stream(times,xv,times,u,beta),g)
        u[-4:,:,:]=0.
        self.assertFalse(np.array_equal(stream(times,xv,times,u,beta),g))
