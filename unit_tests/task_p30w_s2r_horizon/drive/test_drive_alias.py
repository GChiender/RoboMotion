import unittest
import numpy as np
from s2r_horizon import drive_alias as a

class Alias(unittest.TestCase):
    def test_linear(self):
        rng=np.random.default_rng(2331)
        x=rng.normal(size=(150,16)).cumsum(0)
        y=np.full((150,7,16),3.)
        y[:,3,3]=.75*x[:,3]+.25*x[:,15]+2
        y[1:,1,3]=.51*x[:-1,3]
        y[:-1,1,3]+=.24*x[1:,3]
        v,rem,cond=a.coefficient(x,y,3)
        self.assertTrue(0<rem<1)
        self.assertGreater(cond,1)
        z=np.zeros((11,7));z[5,3]=.75
        z[4,1]=.51;z[6,1]=.24
        np.testing.assert_allclose(v,z,atol=1e-10)
    def test_collinear(self):
        with self.assertRaises(ValueError):a.coefficient(np.ones((50,16)),np.ones((50,7,16)),3)
    def test_short(self):
        with self.assertRaises(ValueError):a.coefficient(np.ones((20,16)),np.ones((20,7,16)),3)
