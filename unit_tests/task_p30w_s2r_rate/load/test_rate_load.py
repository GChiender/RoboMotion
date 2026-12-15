import unittest
import mujoco as mj
import numpy as np
from s2r_rate import load

class TestMass(unittest.TestCase):
    def setUp(self):
        self.m=mj.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="base_link"><freejoint/><inertial pos="0.01 0 0" mass="2" diaginertia="1 1 1"/>
        <body><joint type="hinge"/><geom type="sphere" size=".04" mass="2"/></body></body>
        </worldbody></mujoco>""")
    def centre(self):
        d=mj.MjData(self.m)
        mj.mj_forward(self.m,d)
        return d.subtree_com[0,0]*1000
    def test_whole_body(self):
        ref=self.centre()
        with load.shifted(self.m,10) as delta:
            self.assertAlmostEqual(self.centre()-ref,5.)
            self.assertAlmostEqual(delta,5.)
        self.assertAlmostEqual(self.centre(),ref)

    def test_restore_error(self):
        ref=self.centre()
        with self.assertRaises(RuntimeError):
            with load.shifted(self.m,-20) as delta:
                self.assertAlmostEqual(delta,-10.)
                raise RuntimeError
        self.assertAlmostEqual(self.centre(),ref)

    def test_invalid(self):
        for v in (3,True,31,-31,np.nan,5.0):
            with self.assertRaises(ValueError),load.shifted(self.m,v):
                pass

class TestScore(unittest.TestCase):
    def test_load(self):
        self.assertAlmostEqual(load.rear_share(np.array([[1.,1.,0.,0.],[0.,0.,1.,5.]])),.75)

    def test_bad_load(self):
        for v in [np.array([[1,0,-1,3]]),np.zeros((4,3)),np.full((2,4),np.nan)]:
            with self.assertRaises(ValueError):load.rear_share(v)

    def test_unloaded(self):
        self.assertIsNone(load.rear_share(np.zeros((3,4))))

    def setUp(self):
        self.old=dict.fromkeys(load.FIELDS,2.)
        self.new=dict.fromkeys(load.FIELDS,1.)
        self.new["peak"]=self.old["peak"]=5.

    def test_joint_criterion(self):
        self.assertTrue(load.better(self.old,self.new))
        for k in load.FIELDS:
            self.assertFalse(load.better(self.old,dict(self.new,**{k:2.})))

    def test_peak(self):
        self.assertTrue(load.better(self.old,dict(self.new,peak=15.)))
        self.assertFalse(load.better(self.old,dict(self.new,peak=15.0001)))

    def test_invalid_score(self):
        for v in [-1,np.inf,np.nan]:
            with self.assertRaises(ValueError):load.better(self.old,dict(self.new,leg=v))

class TestStatic(unittest.TestCase):
    def test_min(self):
        residuals={mm:(mm+5)**2 for mm in load.OFFSETS}
        self.assertEqual(load.best_static(residuals),-5)

    def test_tie(self):
        self.assertEqual(load.best_static(dict.fromkeys(load.OFFSETS,1.)),0)

    def test_missing(self):
        with self.assertRaises(ValueError):load.best_static({0:0.,-5:1.})
        with self.assertRaises(ValueError):load.best_static(dict.fromkeys(load.OFFSETS,np.nan))

class TestPitch(unittest.TestCase):
    def test_axes(self):
        a=np.pi/12
        s,c=np.sin(a),np.cos(a)
        np.testing.assert_allclose(load.pitch(np.array([[0,s,0,c],[0,-s,0,c],[s,0,0,c],[0,0,s,c]])),
                                   [30,-30,0,0],atol=1e-10,rtol=0)
    def test_invalid(self):
        with self.assertRaises(ValueError):load.pitch(np.zeros((1,4)))
