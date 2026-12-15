import unittest
import numpy as np
from s2r_stride.slip import estimate

class SlipTest(unittest.TestCase):
    def test_two_wheels_disagree(self):
        # Both can be off by 0.2 m/s in opposite directions. Smaller RMS is impossible.
        v=np.array([[[0.,0.],[.4,0.],[1.,0.],[2.,0.]]])
        self.assertAlmostEqual(estimate(v,np.array([[True,True,False,False]]))[0],.2)
    def test_stand_correction(self):
        from s2r_stride.slip import gaps
        z=np.array([[-.2,-.18,-.21,-.19]]*11)
        z[-1,2]+=.05
        gap=gaps(z,np.arange(11)>=10,True)
        np.testing.assert_allclose(gap[0],np.zeros(4),atol=1e-12)
        np.testing.assert_allclose(gap[-1],[0,0,.05,0],atol=1e-12)

    def test_cannot_identify_common_slip(self):
        v=np.zeros((3,4,2))
        mask=np.ones((3,4),bool)
        np.testing.assert_allclose(estimate(v+923,mask),0.)
        mask[0,1:]=False
        mask[1]=False
        self.assertTrue(np.isnan(estimate(v,mask)[:2]).all())

    def test_lower_bound(self):
        from s2r_stride.slip import solve
        gen=np.random.default_rng(154)
        v=gen.normal(size=(20,4,2))
        mask=gen.random((20,4))>.3
        mask[:,:2]=True
        mu,s=solve(v,mask)
        shift=gen.normal(size=(20,2))
        np.testing.assert_allclose(estimate(v+shift[:,None],mask),s)
        true=np.sum(np.sum((v-shift[:,None])**2,2)*mask,1)/mask.sum(1)
        np.testing.assert_allclose(true,s*s+np.sum((mu-shift)**2,axis=1))

    def test_invalid_axes(self):
        for v,mask in [(np.empty((5,3,2)),np.ones((5,3),bool)),
                       (np.full((2,4,2),np.nan),np.ones((2,4),bool)),
                       (np.zeros((2,4,2)),np.ones((2,4)))]:
            with self.assertRaises(ValueError):estimate(v,mask)

    def test_missing_prefix(self):
        from s2r_stride.slip import gaps
        with self.assertRaises(ValueError):gaps(np.zeros((11,4)),np.arange(11)>=9,True)
        with self.assertRaises(ValueError):gaps(np.zeros((9,4)),np.zeros(9,bool),True)

    def test_board_time(self):
        from s2r_stride.slip import stamp
        times=np.arange(10,dtype=np.int64)*4_000_000
        query=np.array([0,1,4_000_000,40_000_000])
        np.testing.assert_array_equal(stamp({'t':times},query,'t',4),[0,0,1,9])
        for bad in [np.delete(times,6),times[::-1],times[1:],times[:-1]]:
            with self.assertRaises(ValueError):stamp({'t':bad},query,'t',4)

    def test_independent_tread_offsets(self):
        from s2r_stride.slip import pair_bound
        # Two perpendicular segments intersect inside, parallel ones are separated by one.
        mid=np.array([[[0,0],[.2,.7],[10,0],[20,0]],[[0,0],[.2,1],[10,0],[20,0]]],float)
        edge=mid.copy()
        edge[:,0,0]+=1
        edge[0,1,1]+=1
        edge[1,1,0]-=1
        np.testing.assert_allclose(pair_bound(mid,edge),[0,.5],atol=1e-12)

    def test_endpoint_and_degenerate(self):
        from s2r_stride.slip import pair_bound
        mid=np.array([[[0,0],[1,0],[10,0],[20,0]]],float)
        self.assertAlmostEqual(pair_bound(mid,mid)[0],.5)
        edge=mid.copy()
        edge[0,0,0]=.1
        edge[0,1,0]=.8
        self.assertAlmostEqual(pair_bound(mid,edge)[0],.35)
        self.assertAlmostEqual(pair_bound(mid[:,::-1],edge[:,::-1])[0],.35)

    def test_bound_does_not_exceed_feasible_pair(self):
        from s2r_stride.slip import pair_bound
        rng=np.random.default_rng(17)
        mid=rng.normal(size=(36,4,2))
        edge=mid+rng.normal(size=mid.shape)
        independent=mid+(edge-mid)*rng.uniform(-1,1,size=(36,4,1))
        i,j=np.triu_indices(4,1)
        feasible=np.min(np.linalg.norm(independent[:,i]-independent[:,j],axis=2)/2,axis=1)
        self.assertTrue(np.all(pair_bound(mid,edge)<=feasible+1e-12))

    def test_sensor_coverage(self):
        from s2r_stride.slip_replay import compare_support
        selected=np.array([True,False])
        near=np.array([[True,True,False,False]]*2)
        truth=np.array([[True,False,True,False]]*2)
        report=compare_support(selected,near,truth)
        self.assertEqual(report,dict(tp=1,fp=1,fn=1,tn=1,precision=.5,recall=.5))
        none=compare_support(~np.ones(2,bool),near,truth)
        self.assertIsNone(none['precision'])
        self.assertIsNone(none['recall'])

    def test_joint_reordering(self):
        from s2r_stride.slip_replay import states
        native=[f'{k}_{j}_joint' for k in ('FL','RL','FR','RR') for j in ('hip','thigh','calf','foot')]
        axes=[f'{k}_{j}_joint' for j in ('hip','thigh','calf','foot') for k in ('FL','FR','RL','RR')]
        t=np.arange(50)*1_000_000
        u=np.zeros((50,16,6));u[:,3::4,4]=3
        imu=np.zeros((50,10));imu[:,9]=1
        q=np.tile(np.arange(16),(50,1))
        raw=dict(send_ns=t,raw_target_send_ns=t,raw_imu_send_ns=t,raw_target=u,raw_imu=imu,
                 joint_names=native,q=q,dq=q*10.)
        z=dict(axes=axes,t=t[[1,21,41]])
        x,walk,repeated,ages=states(raw,z)
        self.assertTrue(walk.all() and repeated.all() and (ages==0).all())
        np.testing.assert_array_equal(x[0,38:42],[30,110,70,150])
        raw['raw_target'][21,3,4]=5
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):states(raw,z)
