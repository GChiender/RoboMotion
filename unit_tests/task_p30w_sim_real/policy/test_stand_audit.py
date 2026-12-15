"""Stand contract tests for the archived default P30W configuration."""
import unittest
import numpy as np
import stand_audit as st


class Contract(unittest.TestCase):
    def test_board_time_ns_and_ramp(self):
        begin=1797054587529338716
        end=begin+10_000_000_000
        for sign in [-1,1]:
            times=np.array([begin-1,begin+1,begin+10_000_000,begin+10_000_001,
                            begin+150_000_000,begin+500_000_000,end+28_000_000,end+200_000_000])
            target=np.array([0,.0015,.0015,.006,.22335848,.234,.2205,0.])
            np.testing.assert_allclose(st.command(times,begin,end,.18*sign),target*sign,atol=1e-7,rtol=0)

    def test_refuse_other_profiles(self):
        for end,value in [(99,.18),(10000000000,.22),(10000000000,np.nan)]:
            with self.assertRaises(ValueError):
                st.command(np.array([0]),100,end,value)

    def test_mode_fingerprint(self):
        x=np.zeros((5,16,7))
        x[:,:,3:6]=np.tile([[80,9,150]]*3+[[0,5,60]],(4,1))
        x[2,:,3:6]=np.tile([[80,9,110]]*3+[[0,3,60]],(4,1))
        x[2,3,1]=.4
        np.testing.assert_array_equal(st.modes(x),[True,True,False,True,True])
        for row,j,col in [(0,3,1),(4,7,4),(1,12,5),(2,5,5)]:
            y=x.copy()
            y[row,j,col]+=1
            with self.assertRaises(ValueError):
                st.modes(y)

    def test_layout(self):
        data=np.arange(2*5*45).reshape(2,5,45)
        for order, ref in [('chronological',data),('reverse',data[:,::-1]),
                           ('component',data.transpose(0,2,1))]:
            np.testing.assert_array_equal(st.packed(data,order),ref.reshape(2,225))

    def test_first_post_tick_has_no_hidden_leg_input(self):
        x=np.ones((6,45))
        x[0,30:42]=7
        f=st.frames(x,True)
        self.assertEqual(f.shape,(6,5,45))
        self.assertFalse(f[0,:4].any())
        self.assertFalse(f[0,4,30:42].any())
        self.assertTrue((f[1,4,30:42]==1).all())
        self.assertTrue((f[0,4,:30]==1).all())
        self.assertTrue((x[0,30:42]==7).all())
        np.testing.assert_array_equal(st.frames(x,False),np.stack([x[:5],x[1:]]))

    def test_previous_sample_only_and_unseen_edges(self):
        last=st.previous(np.array([1,4,5,7,8]),np.array([4,5,6]),0)
        np.testing.assert_array_equal(last,[0,1,2])
        with self.assertRaises(ValueError):
            st.previous(np.array([1,4,5,7,8]),np.array([1,4]),0)

    def test_reject_inconsistent_policy_ticks(self):
        stand=np.ones(100,dtype=bool)
        stand[40:65]=False
        t=np.r_[10,20,30,40,50,60,65,75,85,95]
        np.testing.assert_array_equal(st.split(t,stand),[3,6])
        with self.assertRaises(ValueError):
            st.split(np.delete(t,1),stand)

    def test_se2_single_step(self):
        t=1000000*np.arange(1,401,20)
        vel=np.zeros((len(t),3))
        vel[1:15,2]=-.18
        self.assertEqual(st.edges(t,vel),(21000000,301000000,-.18))
        vel[7,2]=0
        with self.assertRaises(ValueError):
            st.edges(t,vel)

    def test_onnx_replay_development(self):
        result,arrays=st.audit(st.TRIALS[0])
        self.assertEqual(result['n'],524)
        self.assertEqual(result['n_post'],345)
        self.assertLess(result['one_step']['max_abs_rad'],1e-6)
        self.assertLess(result['recursive']['max_abs_rad'],2e-6)
        self.assertGreater(result['post_first_five']['copy_first']['rmse_rad'],.05)
        self.assertEqual(arrays['observed_rad'].shape,(524,12))
        self.assertTrue(np.all(arrays['imu_ns']<arrays['target_ns']))
        self.assertTrue(np.all(arrays['state_ns']<arrays['target_ns']))
