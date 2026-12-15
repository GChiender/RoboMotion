import math
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Tools/p30_route_sim'))
import slip_drive as sd
import rig_drive as base

class SlipControl(unittest.TestCase):
    def test_camera_sees_left_drift_steer_right(self):
        s=sd.VisualSlip()
        cfg=base.profile('P30W')
        obs={'accepted':True,'sources':['front','rear','external'],'depth_only':False}
        odom=np.array([.18,0.,0.])
        for i in range(12):
            s.observe(i*.4,np.zeros(3),np.array([0,.0048,0]),obs,odom)
        cmd=s.steer(4.4,cfg,np.zeros(3),np.zeros(3),odom,'outbound')
        self.assertLess(cmd[2],-.05)
        self.assertEqual(cmd[1],0.)

    def test_ignores_unobservable_stale_and_stop(self):
        s=sd.VisualSlip()
        cfg=base.profile('P30W')
        odom=np.array([.18,0.,0.])
        for i in range(16):
            s.observe(i*.4,np.zeros(3),np.array([0.,.008,0.]),{'accepted':True,'depth_only':True,'sources':['external']},odom)
        self.assertAlmostEqual(s.steer(6.4,cfg,np.zeros(3),np.zeros(3),odom,'outbound')[2],0.)
        for i in range(17,30):
            s.observe(i*.4,np.zeros(3),np.array([0.,-.005,0.]),{'accepted':True,'depth_only':False,'sources':['rear']},odom)
        self.assertGreater(s.steer(11.6,cfg,np.zeros(3),np.zeros(3),odom,'return')[2],.05)
        self.assertAlmostEqual(s.steer(17.,cfg,np.zeros(3),np.zeros(3),odom,'return')[2],0.)
        np.testing.assert_array_equal(s.steer(11.6,cfg,np.zeros(3),np.zeros(3),odom,'stop'),np.zeros(3))

class SlipExperiment(unittest.TestCase):
    def test_same_pair_parameters_except_sign_and_ten_initial_offsets(self):
        truths=set()
        for i in range(1,11):
            a,b=sd.paired_input('left',i),sd.paired_input('right',i)
            self.assertEqual(a['initial_estimate'],b['initial_estimate'])
            self.assertEqual(a['initial_truth'],b['initial_truth'])
            self.assertEqual(a['disturbance']['amplitude_scale'],b['disturbance']['amplitude_scale'])
            self.assertEqual(a['disturbance']['lateral_phase_rad'],b['disturbance']['lateral_phase_rad'])
            self.assertEqual(a['disturbance']['lateral_sign'],-b['disturbance']['lateral_sign'])
            truths.add(tuple(a['initial_truth']))
        self.assertEqual(len(truths),10)

    def test_wheel_dynamics_match_frozen_plant_with_original_disturbance(self):
        q=sd.paired_input('left',1)
        q['initial_truth']=[0.,0.,0.]
        q['disturbance'].update(amplitude_scale=1.,lateral_phase_rad=0.)
        cfg=base.profile('P30W')
        a,b=base.Plant(cfg),sd.PairedPlant(cfg,q)
        for i in range(100):
            cmd=np.array([.13,0.,np.sin(i*.06)*.35])
            a.advance(cmd,i*base.DT)
            b.advance(cmd,i*base.DT)
            np.testing.assert_allclose(a.pose,b.pose,atol=1e-14)
            np.testing.assert_allclose(a.vel,b.vel,atol=1e-14)

    def test_zero_lateral_has_no_body_frame_side_velocity(self):
        p=sd.PairedPlant(base.profile('P30W'),sd.paired_input('none',1))
        p.advance(np.array([.16,0.,-.25]),1.)
        self.assertEqual(p.vel[1],0.)

class SlipPivot(unittest.TestCase):
    def test_pivot_correction_requires_fresh_informative_vision(self):
        s=sd.VisualSlip()
        cfg=base.profile('P30W')
        move=np.array([.18,0.,0.])
        turn=np.array([0.,0.,.56])
        obs={'accepted':True,'depth_only':False,'sources':['rear']}
        for i in range(12):
            s.observe(i*.4,np.zeros(3),np.array([0.,.0048,0.]),obs,move)
        cmd=s.steer(4.4,cfg,np.zeros(3),np.zeros(3),turn,'dock')
        self.assertGreater(cmd[0],0.)
        self.assertLessEqual(cmd[0],sd.PARAMS['turn_delta_v_limit_mps'])
        self.assertEqual(cmd[2],base.feedback(cfg,np.zeros(3),np.zeros(3),turn,'dock')[2])
        for i in range(12,18):
            s.observe(i*.4,np.zeros(3),np.ones(3),{'accepted':True,'sources':['external'],'depth_only':True},turn)
        np.testing.assert_equal(s.steer(6.8,cfg,np.zeros(3),np.zeros(3),turn,'dock'),
                                base.feedback(cfg,np.zeros(3),np.zeros(3),turn,'dock'))
