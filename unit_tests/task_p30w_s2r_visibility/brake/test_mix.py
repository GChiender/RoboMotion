import unittest
import numpy as np
from s2r_visibility import brake_mix as mix

class Mixed(unittest.TestCase):
    def test_joint_effect(self):
        v=np.array([30-8*(s&1)+2*bool(s&2)-6*((s&12)==12) for s in range(32)])
        np.testing.assert_allclose(mix.shapley(v),[8,-2,3,3,0],atol=1.e-12)
    def test_five_channels(self):
        a=np.ones((10,38))
        b=a*4
        c=mix.replace(a,b,1+8)
        self.assertTrue((c[:,:3]==4).all())
        self.assertTrue((c[:,22:34]==4).all())
        self.assertTrue((c[:,18:22]==1).all())
        self.assertTrue((c[:,34:]==1).all())
        self.assertTrue((a==1).all())
    def test_subsets(self):
        with self.assertRaises(ValueError):mix.shapley(np.zeros(31))
        with self.assertRaises(ValueError):mix.shapley(np.full(32,np.nan))
