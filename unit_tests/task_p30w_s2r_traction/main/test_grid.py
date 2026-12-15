import numpy as np
import unittest
import mujoco as mj
from s2r_traction import grid as g


class Floor(unittest.TestCase):
    def test_split(self):
        self.assertEqual(g.rank({k:(2.,1.) for k in ['D1L','D1R','CL2','CR1']}),(2.,2.))
        with self.assertRaises(ValueError):g.rank({k:(1.,1.) for k in ['D1L','D1R','CL3','CR1']})
    def test_installed(self):
        m=g.plant(g.W,(.4,.01,.85,10.,.003,.005))[0].model
        d=mj.MjData(m)
        d.qpos[2]=.74
        mj.mj_forward(m,d)
        self.assertTrue(d.ncon)
        for contact in d.contact:
            self.assertEqual(contact.dim,6)
            np.testing.assert_allclose(contact.friction,[.4,.4,.005,.003,.003])
            np.testing.assert_allclose(contact.solref,[.01,1.])
            np.testing.assert_allclose(contact.solimp[:2],[.85,.95])
    def test_negative(self):
        with self.assertRaises(ValueError):g.plant(g.W,(.7,.005,.9,100.,-.001,0.))
    def test_primitive(self):
        self.assertAlmostEqual(g.loss(dict(speed=.15,position=.02,gyro=.05,worst_leg=.02,worst_wheel=.15,tilt=1.,peak=3.,yaw=3.)),8.)
