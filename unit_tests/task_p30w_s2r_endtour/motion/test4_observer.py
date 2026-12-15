import copy,unittest
import numpy as np
from s2r_endtour.motion_observer import observe,solve,MS
from s2r_sameworld.dynamics_run import world,AXES,LAG
class Support(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot,cls.ids=world()

    def setUp(self):
        self.t=MS*np.arange(10,45,5)
        self.s=MS*np.arange(2,44,2)
        self.q=np.zeros((len(self.s),16,8))
        self.q[:,4:8,0]=.85
        self.q[:,8:12,0]=-1.6
        self.u=np.zeros_like(self.q)
        self.u[:,:,5]=100.
        self.z=np.zeros((len(self.t),10))
        self.z[:,2]=9.81
        self.z[:,9]=1
        self.seed=30*MS

    def estimate(self):
        return observe(self.robot,self.ids,self.t,self.z,self.s,self.q,self.s,self.u,self.seed,LAG)[0]

    def test_flat_equilibrium(self):
        base=self.estimate()
        for l in base['loads'].values():self.assertAlmostEqual(l['base_z'],self.robot.model.body_subtreemass[1]*9.81)
        self.assertEqual(set(base['vz'].values()),{0.})

    def test_no_future_payload(self):
        before=self.estimate()
        self.z[self.t>self.seed]=np.nan
        self.q[self.s>self.seed]=np.nan
        self.u[self.s>self.seed]=np.nan
        after=self.estimate()
        for k in before['loads']:
            np.testing.assert_equal(before['loads'][k]['normal'],after['loads'][k]['normal'])
        self.assertEqual(before['vz'],after['vz'])

    def test_motor_order(self):
        self.ids=self.ids[::-1]
        with self.assertRaises(ValueError):self.estimate()
    def test_error(self):
        self.q[8,7,6]=1
        # Index 8 lands at 18 ms, not in the selected IMU subset.
        self.estimate()
        self.q[9,7,6]=1
        with self.assertRaises(ValueError):self.estimate()
