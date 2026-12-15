import inspect
import unittest
import numpy as np
from s2r_jointloop import land_replay as rep
from s2r_jointloop.land import GeometryGate
from s2r_jointloop.land_camera import render

class Replay(unittest.TestCase):
    def setUp(self):
        scene=dict(size=[9,7],boxes=[[4.,2.,4.5,5.,1.1]])
        self.q=[2.,3.5,.58,1.,0.,0.,0.]
        self.gate=GeometryGate(scene)
        self.frame=render(scene,900,self.q,noise=False)
        self.true=(2.,3.5,0.)
        self.err=(2.065,3.5,0.)
        self.goal=(2.1,3.5,0.)

    def test_no_ground_truth(self):
        self.assertEqual(tuple(inspect.signature(rep.decide).parameters),
            ('gate','now_ms','frame','prior','goal','old_accept','map_shift_m','has_estimate'))

    def test_common_fault(self):
        d=rep.decide(self.gate,1000,self.frame,self.err,self.goal,True,0.,True)
        self.assertFalse(d['accepted'])
        self.assertFalse(d['discharge'])
        self.assertTrue(d['conflict'])
        # A physical map registered to the same wrong frame can hide the common shift.
        e=rep.decide(self.gate,1000,self.frame,self.err,self.goal,True,.065,True)
        self.assertTrue(e['accepted'])
        self.assertTrue(e['discharge'])
        self.assertLess(abs(e['xy_m'][0]-self.err[0]),.001)

    def test_no_override_or_guessed_prior(self):
        d=rep.decide(self.gate,1000,self.frame,self.true,self.true,False,0.,True)
        self.assertTrue(d['allow'])
        self.assertFalse(d['accepted'])
        self.assertFalse(d['discharge'])
        d=rep.decide(self.gate,1000,self.frame,self.true,self.true,True,0.,False)
        self.assertTrue(d['accepted'])
        self.assertIsNone(d['discharge'])

    def test_history(self):
        t=np.arange(-3180,1001,20)
        obs=np.stack([t,t/1.e4,t,t,t,t],axis=1)
        p=np.tile(self.q,(50,1));p[:,0]=np.arange(20,1001,20)
        q,prior=rep.read_at(p,obs,900)
        self.assertEqual(q[0],900)
        self.assertEqual(prior[0],.09)
        obs[-6,5]-=20
        with self.assertRaises(ValueError):rep.read_at(p,obs,900)

    def test_dynamic_blocker(self):
        z=self.frame['depth_mm']
        masked=rep.mask(z,'block')
        self.assertEqual(masked[0,96],600)
        self.assertTrue(np.all(masked<=z))
        self.assertTrue(np.array_equal(masked[1],z[1]))
        self.assertEqual(z[0,96],1750)
        self.assertEqual(rep.mask(z,'blackout').sum(),0)

    def test_independent_evaluation(self):
        p=np.zeros((26,13));p[:,:7]=self.q
        p[0,7]=.07
        self.assertTrue(rep.score(p,self.true)['valid'])
        self.assertFalse(rep.score(p,self.goal)['valid'])
        p[1,7]=.011
        self.assertFalse(rep.score(p,self.true)['valid'])
        p[1,7]=0.;p[1,12]=-.051
        self.assertFalse(rep.score(p,self.true)['valid'])
        p[1,12]=0.;p[-1,3]=np.nan
        with self.assertRaises(ValueError):rep.score(p,self.true)
