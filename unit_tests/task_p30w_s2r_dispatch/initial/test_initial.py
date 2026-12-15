import unittest
import numpy as np
from s2r_dispatch.initial import strict, elevation, choose, blend, block_weights

class Initial(unittest.TestCase):
    def test_cut(self):
        t=np.arange(20,dtype=np.int64)*2_000_000
        v=np.column_stack([t*1e-6,t*1e-6])
        v[5:]=np.nan
        np.testing.assert_array_equal(strict(t,v,10_000_000,np.array([3,8,9])*1_000_000,4),[[3,3],[8,8],[8,8]])
        with self.assertRaises(ValueError):strict(t,v,10_000_000,np.array([10_000_000]),4)
    def test_depth(self):
        self.assertAlmostEqual(elevation(lambda z:-z*1e4,20.),-.002,places=6)
        self.assertEqual(elevation(lambda z:1.,120.),-.008)
    def test_guard(self):
        # A single conditional group above the admissibility ceiling prevents selection.
        r=np.ones((3,3,2,3));r[1]*=.93;r[2]*=.7;r[2,0,:,0]=1.021
        self.assertEqual(choose(r)[:2],(1,2))
        with self.assertRaises(ValueError):choose(r[:,1:])
    def test_fusion(self):
        q=blend(np.array([1.,2.,3.,.001]),np.array([0.,0.,1.,-.003]),.5)
        np.testing.assert_allclose(q,[.5,1.,2.,-.001])
    def test_resample(self):
        w=block_weights([7,13],100)
        np.testing.assert_equal(w.shape,(100,20))
        np.testing.assert_equal(w[:,:7].sum(1),np.full(100,7))
        np.testing.assert_equal(w[:,7:].sum(1),np.full(100,13))
