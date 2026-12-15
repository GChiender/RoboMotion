import unittest
import numpy as np
from s2r_lookahead.last_math import swap,shapley,slots

class Last(unittest.TestCase):
    def test_observation_groups(self):
        a=np.zeros((6,57));b=np.ones_like(a)
        c=swap(a,b,1,'history')
        self.assertTrue((c[:4,:6]==1).all())
        self.assertEqual(c.sum(),24)
        self.assertFalse(a.any())
        self.assertTrue((swap(a,b,31)==1).all())
        self.assertEqual(swap(a,b,2,'now').sum(),48)
    def test_shapley(self):
        x=shapley([16.-(i&1)-2*((i>>1)&1)-3*((i&3)==3) for i in range(32)])
        np.testing.assert_allclose(x,[2.5,3.5,0,0,0])
    def test_edges(self):
        u=np.zeros((120,16,6))
        u[::10,:,0]=1
        u[:,:,0]=np.cumsum(u[:,:,0],axis=0)
        np.testing.assert_array_equal(slots(u,100),[50,60,70,80,90,100])
        with self.assertRaises(ValueError):slots(u,102)
