import unittest
from s2r_contact import tune


class Fit(unittest.TestCase):
    def test_split(self):
        def row(n):
            return dict(source=n,n=4000 if n=='D1L' else 4100,position=.02,speed=.15,gyro=.05,
                worst_leg=.02,worst_wheel=.15,tilt=1.,peak=3.)
        self.assertAlmostEqual(tune.cost([row('D1L'),row('D1R')]),7.)
        for n in ['CL2','D2R','D2L','D1L']:
            with self.assertRaises(ValueError):tune.cost([row('D1L'),row(n)])
    def test_new_bot(self):
        b,v=tune.make([1.,.015,.05,.45,5.5],[.2,.1,.05,2.,5.5,.6])
        self.assertAlmostEqual(b.model.dof_armature[b.model.joint('RL_calf_joint').dofadr[0]],.05)
        self.assertEqual(v['FL_thigh_joint']['delay_ms'],5.5)
        self.assertAlmostEqual(b.model.geom('RR_foot_0').friction[0],.6)
