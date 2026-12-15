"""SR13 cross-grid evidence. Synthetic guards before opening real archives."""
import unittest
import numpy as np
import cross_grid as cg


class CrossTests(unittest.TestCase):
    def test_x1_inverse_permutation(self):
        order=np.r_[4:16,0:4]
        raw=np.arange(2*16*6).reshape((2,16,6))
        pre=np.zeros((2,16,6))
        stamps,mit=cg.assemble(np.array([10,30]),order,np.array([-5_000_000,-10]),pre,raw,0)
        np.testing.assert_array_equal(stamps,[-5_000_000,-10,10,30])
        np.testing.assert_array_equal(mit[2:,order],raw)
        np.testing.assert_array_equal(mit[:2],pre)

    def test_x1_missing_prefix(self):
        args=[np.array([1,2]), np.arange(16),np.array([-4_499_999]),
              np.zeros((1,16,6)),np.zeros((2,16,6)),0]
        self.assertRaises(ValueError,cg.assemble,*args)
        args[2][0]=-4_500_000
        self.assertEqual(len(cg.assemble(*args)[0]),3)
        args[0][1]=1
        self.assertRaises(ValueError,cg.assemble,*args)
        args[0][1]=2
        args[1][0]=1
        self.assertRaises(ValueError,cg.assemble,*args)

    def test_x2_nonadditive(self):
        x=dict(NN=1.,NU=-2.,UN=4.,UU=10.)
        out=cg.contrast(x)
        self.assertEqual(out,dict(diagonal=9.,grid_N=-3.,grid_U=6.,mit_N=3.,mit_U=12.,interaction=9.))

    def test_x2_invalid_prefix(self):
        self.assertEqual(cg.cutoff(np.array([.1,5.,-5.01,.5]),np.ones(4)),2)
        self.assertEqual(cg.cutoff(np.zeros(4),np.array([.1,.099,.8,.9])),1)
        self.assertEqual(cg.cutoff(np.zeros(4),np.ones(4)),4)

    def test_x3_first_crossing(self):
        t=np.array([1,3,8,10])
        self.assertEqual(cg.first(t,[0.,1.,-1.1,-.5],1.),8)
        self.assertIsNone(cg.first(t,[0.,1.,-1.,0.],1.))
        self.assertRaises(ValueError,cg.first,t[::-1],np.ones(4),0.)

    def test_x3_common_grid(self):
        a=np.array([0,5,10,15])
        b=np.array([0,5,8,10,15])
        np.testing.assert_array_equal(cg.common_indices(a,b),[0,1,3,4])
        self.assertRaises(ValueError,cg.common_indices,a,b[[0,1,2,4]])
