import unittest
import numpy as np
from s2r_precision.drag import Drag

class Brake(unittest.TestCase):
    def setUp(self):
        self.a=Drag('ramp')
        self.m=np.zeros((16,6))
        self.m[-4:,4:]=[12,60]
        self.v=np.array([.25,-.25,.1,0])
    def call(self,v=None,angle=12.49,cmd=0):
        return self.a.apply(np.array([cmd,0.,0.]),np.full(4,angle),self.v if v is None else v,self.m)
    def test_sequence(self):
        for _ in range(2):np.testing.assert_array_equal(self.call(),self.m)
        self.assertAlmostEqual(self.call()[-2,2],-.06)
        for _ in range(10):out=self.call()
        np.testing.assert_allclose(out[-4:,2],[-1.2,1.2,-.6,0.])
        np.testing.assert_array_equal(out[:-4],self.m[:-4])
        np.testing.assert_array_equal(out[-4:,[0,1,3,4,5]],self.m[-4:,[0,1,3,4,5]])
        np.testing.assert_array_equal(self.m[:,2],0)
    def test_below_cap(self):
        for _ in range(12):self.assertEqual(abs(self.call(angle=-12.489)[:,2]).max(),0.)
        for _ in range(12):out=self.call(angle=-12.49)
        self.assertLess(out[-4,2],0)
    def test_reset(self):
        for _ in range(12):self.call()
        np.testing.assert_array_equal(self.call(cmd=-1.e-8),self.m)
        for _ in range(2):np.testing.assert_array_equal(self.call(),self.m)
        self.assertLess(self.call()[-4,2],0)
    def test_fast(self):
        for _ in range(4):self.call()
        np.testing.assert_array_equal(self.call(v=self.v*1.001),self.m)
        for _ in range(2):np.testing.assert_array_equal(self.call(),self.m)
        self.assertAlmostEqual(self.call()[-4,2],-.15)
    def test_reject(self):
        for bad in [np.array([np.nan,0.,0.,0.]),np.zeros(3)]:
            with self.assertRaises(ValueError):self.call(v=bad)
        self.m[-1,0]=1.
        with self.assertRaises(ValueError):self.call()
    def test_passive_sample(self):
        r=np.random.default_rng(2)
        for _ in range(100):
            v=r.uniform(-.25,.25,4)
            y=self.call(v)[-4:,2]
            self.assertLessEqual(float(y@v),0.)
            self.assertLessEqual(float(abs(y).max()),1.2)
