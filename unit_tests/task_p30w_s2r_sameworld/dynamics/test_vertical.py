import unittest
import numpy as np
from s2r_sameworld.dynamics_vertical import estimate

class Estimate(unittest.TestCase):
    def setUp(self):
        self.t=1797045439339255063+np.array([0,5_100_001,9_600_004,15_200_000,20_000_123])
        self.z=.55-(self.t-self.t[0])*1e-9*.24
        self.j=self.t-2_000_000

    def test_slope(self):
        self.assertAlmostEqual(estimate(self.t,self.j,self.z),-.24,places=11)
        self.assertAlmostEqual(estimate(self.t,self.j,np.ones(5)*.5),0.)

    def test_sample(self):
        z=self.z.copy()
        z[2]+=.002
        direct=np.polyfit((self.t-self.t[0])/1e9,z,1)[0]
        self.assertAlmostEqual(estimate(self.t,self.j,z),direct,places=11)

    def test_order(self):
        for change in (-5_100_001,6_000_000):
            t=self.t.copy();t[1]+=change
            with self.assertRaises(ValueError):estimate(t,t,self.z)
        for gap in (-1,4_000_001):
            with self.assertRaises(ValueError):estimate(self.t,self.t-gap,self.z)
    def test_bad_height(self):
        for z in (self.z[:4],self.z*0,self.z*4,np.ones(5)*np.nan):
            with self.assertRaises(ValueError):estimate(self.t,self.j,z)

    def test_clock_origin(self):
        t=self.t-self.t[0]
        for delta in (0,1_000_000,2_000_000):
            with self.assertRaises(ValueError):
                estimate(t+delta,t+delta-2_000_000,self.z)
