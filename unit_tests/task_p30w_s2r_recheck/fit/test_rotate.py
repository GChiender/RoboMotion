import unittest
import numpy as np
from s2r_recheck import rotate as r

class TestTurn(unittest.TestCase):
    def test_delays(self):
        self.assertTrue(callable(getattr(r,'delays',None)))
        names=list(reversed(r.st.dyn.JOINTS))
        d=dict(zip(names,r.delays(names,True,5).ravel()))
        self.assertEqual(d['RL_foot_joint'],10)
        self.assertEqual(d['FL_calf_joint'],12)
        self.assertEqual(d['RL_calf_joint'],0)
        self.assertEqual(d['FR_hip_joint'],8)
        with self.assertRaises(ValueError):r.delays(names[:-1],True,5)
    def test_profile(self):
        self.assertTrue(callable(getattr(r,'profile',None)))
        t=np.arange(20)*2_000_000
        u=np.zeros((20,7));u[:,4]=3.;u[:,1]=np.sin(np.arange(20))
        v=np.linspace(1.,2.,10)
        tau=1.5*(u[7:17,1]-v)
        res=r.profile(t,u,t[10:]+1_000_000,v,tau)
        self.assertAlmostEqual(res['gain'],.5)
        self.assertEqual(res['half_3'],0)
        with self.assertRaises(ValueError):r.profile(t,u,t[:10],v,tau)
