import unittest
import numpy as np
from s2r_rgb import contact as c
from s2r.native import world,record


class Known(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.w=world()

    def test_support(self):
        self.assertTrue(callable(getattr(c,'normals',None)))
        w=self.w
        n=c.normals(w.model,w.data)
        self.assertTrue(np.all(n>85))
        self.assertAlmostEqual(n.sum(),9.81*w.model.body_mass.sum(),delta=4.)
    def test_observation(self):
        self.assertTrue(callable(getattr(c,'geometry',None)))
        w=self.w
        order=[list(w.actor.driver.walk.names).index(n) for n in c.NAMES]
        d=w.data
        x=dict(q=d.qpos[w.qi][order][None,:],v=d.qvel[w.vi][order][None,:],
            omega=d.qvel[None,3:6],attitude=d.qpos[None,3:7],effort=d.qfrc_actuator[w.vi][order][None,:],
            mit=w.previous[None,order,:])
        y=c.geometry(w.model,x)
        self.assertLess(y['gap'].max(),.0003)
        self.assertTrue(np.all((y['balance']>90.)&(y['balance']<200.)))
    def test_rescore(self):
        self.assertTrue(callable(getattr(c,'sample_policy',None)))
        w=world();vs=[];targets=[]
        for cmd in [0.,.12,.5,.8]:
            vs.append(record(w))
            w.step([0.,0.,cmd])
            targets.append(w.previous)
        data=c.sample_policy(world(),np.asarray([0.,.12,.5,.8]),np.array(vs))
        self.assertEqual(data['force'].shape,(40,4))
        self.assertTrue(np.all(data['force'][0,:]>85.))
        self.assertTrue(np.all(data['force']>=0.))
