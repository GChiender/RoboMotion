import unittest
import response as r

class TestResponse(unittest.TestCase):
    def test_s1_smooth_reference(self):
        self.assertEqual([r.target(t, 0., 1., .2) for t in [-1,0,.1,.2,1]], [0,0,.5,1,1])
        self.assertEqual(r.target(0,0.,1.,0),1)

    def test_s2_mapping(self):
        m,_ = r.simulate()
        self.assertEqual([m[k] for k in ('hardware_index','policy_index','actuator_index','limit_Nm')],[1,4,1,110.])
        with self.assertRaises(ValueError):
            r.simulate(joint='FL_foot_joint')

    def test_s3_invalid_args(self):
        for kwargs in [dict(ramp_s=-.1),dict(delta_rad=.15),dict(kp_multiplier=float('nan')),dict(joint='missing')]:
            with self.assertRaises(ValueError):
                r.simulate(**kwargs)

    def test_s4_replay(self):
        step,_=r.simulate(ramp_s=0)
        smooth,x=r.simulate()
        again,y=r.simulate()
        self.assertTrue((x==y).all())
        self.assertEqual(smooth,again)
        self.assertEqual(step['saturation_samples']+smooth['saturation_samples'],0)
        self.assertLess(smooth['peak_abs_effort_rate_Nm_s'],step['peak_abs_effort_rate_Nm_s'])
        self.assertLess(smooth['final_abs_error_rad'],.001)
        self.assertAlmostEqual(smooth['delta_rad'],step['delta_rad'])

    def test_s5_torque_clip(self):
        self.assertEqual([r.clip(i,110) for i in (-300,-110,5,111) ],[-110,-110,5,110])

    def test_s6_inverse_dynamics(self):
        import mujoco as mj
        import yaml
        m = mj.MjModel.from_xml_path(str(r.resource('assets')/'p30w_c0_hw0d3.xml'))
        d = mj.MjData(m)
        c = yaml.safe_load((r.resource('policy')/'locomotion/default/policy.yaml').read_text())
        for name,position in zip(c['joint_names'],c['default_joint_pos'],strict=True):
            d.joint(name).qpos[0] = position
        joint = m.joint('FL_thigh_joint')
        v = joint.dofadr[0]
        for ramp in [0.,.2]:
            _,trace = r.simulate(ramp_s=ramp)
            for time,reference,position,speed,torque,accel,bias in trace[::10]:
                d.qpos[joint.qposadr[0]] = position
                d.qvel[v] = speed
                d.qacc[v] = accel
                mj.mj_inverse(m,d)
                self.assertAlmostEqual(d.qfrc_inverse[v],torque,places=8)
