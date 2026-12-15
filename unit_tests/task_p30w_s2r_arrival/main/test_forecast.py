import unittest
import numpy as np
from s2r_arrival import forecast as f

class Forecast(unittest.TestCase):
    def test_transform(self):
        x=np.arange(1.,11.)
        y=f.reflect(x)
        np.testing.assert_array_equal(y,[1,-2,-3,-4,-5,-6,-7,8,-9,10])
        np.testing.assert_array_equal(f.reflect(y),x)
        self.assertEqual([f.mirror_arm(i) for i in range(5)],[0,2,1,4,3])
    def test_size(self):
        for bad in [[1,2],np.full(10,np.nan)]:
            with self.assertRaises(ValueError):f.reflect(bad)
        with self.assertRaises(ValueError):f.mirror_arm(-1)
    def test_decision(self):
        self.assertEqual(f.propose(0,True,[3.,2.,1.1,1.,1.9]),2)
        self.assertEqual(f.propose(0,True,[-4.,-3.,-1.,-2.,-1.1]),3)
        self.assertEqual(f.propose(0,True,[2.9999,0.,0.,0.,0.]),0)
        self.assertEqual(f.propose(0,True,[3,0,2.95,1,3.1]),0)
    def test_reject(self):
        for arr in [[],[4,2,1,1],[4,2,1,1,np.nan],[4,2,1,1,np.inf]]:
            self.assertEqual(f.propose(0,True,arr),0)
        self.assertEqual(f.propose(0,False,[3.,2.,1.1,1.,1.9]),0)
        self.assertEqual(f.propose(1,True,[3.,2.,1.1,1.,1.9]),1)
    def test_fit_and_symmetry(self):
        rng=np.random.default_rng(44)
        x=rng.normal(size=(60,10));y=rng.normal(size=(60,5))
        model=f.fit(x,y)
        self.assertIn('weights',model)
        for p in x[:6]:
            ok,a=f.predict(model,p)
            inside,b=f.predict(model,f.reflect(p))
            self.assertTrue(ok and inside)
            np.testing.assert_allclose(a,-b[[0,2,1,4,3]],atol=1.e-10)
        self.assertFalse(f.predict(model,np.full(10,500.))[0])
        y[2,2]=np.inf
        with self.assertRaises(ValueError):f.fit(x,y)
