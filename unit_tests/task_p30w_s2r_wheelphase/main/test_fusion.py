import unittest
import numpy as np
from s2r_wheelphase.fusion import support,increment,estimate,combine
class TestSeed(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(25,dtype='i8')*5000000
        self.i=np.zeros((25,10));self.i[:,2]=9.81;self.i[:,9]=1.
        self.v=np.zeros((25,4,3));self.v[:,2:,0]=1
        self.h=np.tile([0,.001,.03,.04],(25,1))
    def test_two(self):np.testing.assert_allclose(support(self.h,self.v,'two'),0)
    def test_four(self):self.assertAlmostEqual(support(self.h,self.v,'four')[0,0],.5)
    def test_gap(self):self.assertLess(support(self.h,self.v,'gap')[0,0],.001)
    def test_translation(self):np.testing.assert_allclose(support(self.h+3,self.v,'gap'),support(self.h,self.v,'gap'))
    def test_rest(self):np.testing.assert_allclose(increment(self.t,self.i),0)
    def test_world(self):
        self.i[:,0]=1
        self.i[:,8:10]=.5**.5
        np.testing.assert_allclose(increment(self.t,self.i)[0],[0,.12,0],atol=1e-12)
    def test_label(self):
        self.i[:,0]=2.
        self.v[:,:,0]=self.t[:,None]*2e-9
        row=estimate(self.t,self.i,self.h,self.v)
        np.testing.assert_allclose(row['gap120'],[.24,0,0],atol=1e-10)
        self.assertAlmostEqual(row['smooth'][0],.12)
    def test_duplicate(self):
        self.t[2]=self.t[1]
        with self.assertRaises(ValueError):increment(self.t,self.i)
    def test_future(self):
        with self.assertRaises(ValueError):increment(self.t[::-1],self.i[::-1])
    def test_shape(self):
        with self.assertRaises(ValueError):support(self.h,self.v[1:],'two')
    def test_invalid(self):
        self.i[0,8]=np.nan
        with self.assertRaises(ValueError):increment(self.t,self.i)
    def test_jump(self):
        self.t[3:]+=15000000
        with self.assertRaises(ValueError):increment(self.t,self.i)
    def test_counter(self):
        a=np.zeros((24,16,6))
        for k in range(8):
            self.assertEqual(combine(a,a+1,k).sum(),24*6*((4 if k&1 else 0)+(8 if k&2 else 0)+(4 if k&4 else 0)))
    def test_mask(self):
        with self.assertRaises(ValueError):combine(self.v,self.v,8)
