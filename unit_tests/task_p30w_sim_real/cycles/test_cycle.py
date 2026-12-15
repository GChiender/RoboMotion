import unittest
import numpy as np
from study import LEG, NS, MS
from cycle import boundaries, phase_metrics, paired, gravity


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(12, dtype=np.int64)*2*MS + 1796983167599787503
        self.target = np.zeros((12,16,7))
        self.target[2:10,LEG,3] = 500.
        self.target[4:7,LEG,0] = np.tile([0.,.8,-1.5],4)
        self.target[9,LEG,0] = np.tile([0.,3.1,-2.5],4)
        self.target[:,~LEG,0] = 12.5

    def bounds(self):
        return boundaries(self.t, self.target, int(self.t[2]))

    def test_half_open_phases_and_integer_ns(self):
        self.assertEqual(self.bounds(), self.t[[2,4,7,10]].tolist())
        self.assertIs(type(self.bounds()[1]), int)

    def test_no_partial_or_next_cycle_matching(self):
        self.target[3,0,3] = 0.
        with self.assertRaises(ValueError):
            self.bounds()
        self.target[3,LEG,3] = 0.
        with self.assertRaises(ValueError):
            self.bounds()

    def test_no_release_before_seated(self):
        self.target[9,0,0] += .05
        with self.assertRaises(ValueError):
            self.bounds()

    def test_no_partial_stance(self):
        self.target[4:7,2,0] = -1.52
        with self.assertRaises(ValueError):
            self.bounds()

    def test_signed_tilt_not_reduced_to_magnitude(self):
        a=np.deg2rad(2)
        q=np.array([[0,np.sin(a),0,np.cos(a)],[0,-np.sin(a),0,np.cos(a)]])
        g=gravity(q)
        np.testing.assert_allclose(g,gravity(-q))
        self.assertAlmostEqual(np.degrees(np.arccos(g[0]@g[1])),8.)

    def test_phase_boundary_and_no_yaw_reset(self):
        v=dict(imu_ns=np.arange(4),state_ns=np.arange(4))
        for key,d in [('q',12),('wheel',4),('gyro',3)]:
            v['real_'+key] = np.zeros((4,d))
            v['sim_'+key] = np.repeat([[0.],[3.],[4.],[100.]],d,axis=1)
        for key in ('tilt','yaw','pitch','roll'):
            v['real_'+key]=np.zeros(4)
            v['sim_'+key]=np.array([0.,3.,4.,100.])
        v['gravity_error_deg']=v['sim_yaw']
        m=phase_metrics(v,1,3)
        self.assertEqual(m['n_imu'],2)
        self.assertAlmostEqual(m['yaw_rmse_deg'],np.sqrt(12.5))
        self.assertAlmostEqual(m['leg_rad'][0],np.sqrt(12.5))
        self.assertEqual(m['tilt_peak_error_deg'],4.)
        self.assertEqual(m['gyro_rad_s'],[np.sqrt(12.5)]*3)

    def test_unverified_and_sampling_ambiguity(self):
        hit=dict(status='estimated',channel='dq',command_effort_change_nm_at_baseline=1.,delay_ms=10.,interval_ms=[8.,10.])
        self.assertIsNone(paired(hit,dict(hit,channel='q')))
        self.assertIsNone(paired(dict(status='ambiguous_command'),hit))
        s=paired(hit,dict(hit,delay_ms=6.,interval_ms=[4.,6.]))
        self.assertEqual(s['real_minus_sim_ms'],4.)
        self.assertEqual(s['bracket_ms'],[2.,6.])
        self.assertTrue(s['sample_within_4ms'])
        self.assertFalse(s['interval_within_4ms'])

class WheelPlaneTests(unittest.TestCase):
    def test_center_plane_is_invariant_to_translation_and_imu_rotation(self):
        from diagnose import center_plane
        xy = np.array([[1.,1.],[-1.,1.],[1.,-1.],[-1.,-1.]])
        pos = np.column_stack([xy, [.004,-.004,-.004,.004]])
        rotated = pos[:,[1,2,0]] + np.array([12.,1.,-3.])
        flat = np.column_stack([xy,xy[:,0]*.01])
        rms = center_plane(np.stack([pos,rotated,flat]))
        np.testing.assert_allclose(rms,[4.,4.,0.],atol=1e-9)

class BoundaryGuardTests(unittest.TestCase):
    def test_exclude_confirmation_in_next_phase(self):
        from cycle import constrain_edge
        r=dict(status='estimated',channel='dq',command_effort_change_nm_at_baseline=1.,delay_ms=1.,interval_ms=[0.,1.],confirmation_ns=120)
        row=dict(real=r,sim=r,command_ns=100)
        bounded=constrain_edge(row,100,120)
        self.assertIsNone(bounded['pair'])
        self.assertEqual(bounded['real']['status'],'phase_boundary')
        self.assertEqual(constrain_edge(row,100,121)['pair']['real_minus_sim_ms'],0.)

    def test_refuse_reactivated_hold(self):
        from cycle import damping_only
        t=np.arange(5)
        x=np.zeros((5,16,7))
        x[4,0,3]=500.
        damping_only(t,x,2,3)
        with self.assertRaises(ValueError):
            damping_only(t,x,2,4)

class DirectionTests(unittest.TestCase):
    def test_opposing_baseline_effort_is_not_the_same_excitation(self):
        # The same MIT command applied to different preloaded legs can reverse sign.
        hit=dict(status='estimated',channel='dq',delay_ms=5.,interval_ms=[3.,5.],
                 command_effort_change_nm_at_baseline=1.)
        other=dict(hit,command_effort_change_nm_at_baseline=-1.)
        self.assertIsNone(paired(hit,other))

