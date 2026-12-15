import numpy as np
import unittest
from s2r_dispatch.initial_height import displacement


class Check(unittest.TestCase):
    def test_parabola(self):
        t=np.array([-2,3,7,15,25],dtype=np.int64)*1_000_000+1797050000000000000
        a=np.full(5,2.)
        self.assertAlmostEqual(displacement(t,a,1797050000000000000,20,.3),.0064,places=11)
    def test_linear(self):
        t=np.array([-2,3,7,15,25],dtype=np.int64)*1_000_000
        self.assertAlmostEqual(displacement(t,t*1e-9,0,20,0.),.02**3/6,places=12)
    def test_short(self):
        t=np.array([-2,3,7,15,25],dtype=np.int64)*1_000_000
        with self.assertRaises(ValueError):displacement(t,np.zeros(5),0,30,0.)
