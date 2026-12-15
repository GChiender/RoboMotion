import unittest
import numpy as np
from s2r_mission import link_check as lc,controller as c

class Settling(unittest.TestCase):
    def test_stop_precedes_proof(self):
        r=lc.stop_profile(2,np.zeros((27,3)),np.zeros((28,2)),np.full(27,.01),np.full(27,.05))
        self.assertEqual((r['zero_ms'],r['quiet_ms'],r['confirmed_ms']),(0,0,500))
    def test_rebound(self):
        v=np.zeros(31);v[29]=.01000001
        r=lc.stop_profile(2,np.zeros((31,3)),np.zeros((32,2)),v,np.zeros(31))
        self.assertTrue(r['over_after'])
    def test_early(self):
        r=lc.stop_profile(2,np.zeros((26,3)),np.zeros((27,2)),np.full(26,.01),np.full(26,.05))
        self.assertIsNone(r['confirmed_ms'])
    def test_active_while_braking(self):
        cmd=np.zeros((31,3));cmd[:5,0]=.1
        r=lc.stop_profile(2,cmd,np.zeros((32,2)),np.zeros(31),np.zeros(31))
        self.assertEqual((r['zero_ms'],r['confirmed_ms']),(60,560))
    def test_spin(self):
        w=np.zeros(32);w[:4]=.06
        r=lc.stop_profile(2,np.zeros((32,3)),np.zeros((33,2)),np.zeros(32),w)
        self.assertEqual(r['confirmed_ms'],540)
    def test_unknown_clock(self):
        with self.assertRaises(ValueError):lc.stop_profile(0,np.zeros((26,3)),np.zeros((26,2)),np.zeros(26),np.zeros(26))

class Inputs(unittest.TestCase):
    def test_pose(self):
        state=c.components(1.,.9,np.pi-.01,(.9,.9),-np.pi)
        self.assertAlmostEqual(state[0],.1)
        self.assertAlmostEqual(state[-1],np.degrees(.01))
    def test_fixed(self):
        rows=[(.15-i*.003,.03,i/10) for i in range(11)]
        x=c.features(rows,0)
        self.assertAlmostEqual(x[0],120.)
        self.assertAlmostEqual(x[3],-1.)
        self.assertAlmostEqual(x[7],30.)
    def test_restart_within_window(self):
        a=c.Terminal(None)
        for i in range(10):a.tick(.85+i*.003,0.,0.,[1.,0.],0.,[.15,0.,0.],True)
        a.tick(.882,0.,0.,[1.,.001],0.,[.15,0.,0.],True)
        self.assertIsNone(a.decision)
