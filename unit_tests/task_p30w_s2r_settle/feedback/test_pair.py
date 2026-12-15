import unittest
import numpy as np
from s2r_settle import pair as a

class Pair(unittest.TestCase):
    def test_nonuniform_integral(self):
        t=np.array([0.,.2,1.,3.])
        x=np.array([0.,.1,1.,1.4,3.])
        actual=a.integ(t,np.c_[t,1-t],x)
        np.testing.assert_allclose(actual,np.c_[x*x/2,x-x*x/2],atol=1e-12)
    def test_keep_timestamp(self):
        for t,q in [([0,0,1],[0]),([0,1,2],[-1]),([0,1,2],[2.1]),([0,2,1],[.5])]:
            with self.assertRaises(Exception):a.integ(np.array(t,float),np.ones((3,1)),np.array(q))
    def test_orientation(self):
        def frame(theta):
            c,s=np.cos(theta),np.sin(theta)
            return np.array([[[c,-s,0],[s,c,0],[0,0,1]]])
        np.testing.assert_allclose(a.lograte(frame(3.12),frame(3.16),np.array([.02])),[[0,0,2]],atol=1e-9)
    def test_saturated_interior(self):
        q=np.array([[0,0],[12.5,1],[1,2],[2,-12.49],[0,3]])
        self.assertEqual(a.eligible(q,2).tolist(),[[False,True],[False,False],[True,False]])
    def test_only_train(self):
        with self.assertRaises(Exception):a.best({'D2':{0:1}})
    def test_parsimony(self):
        self.assertEqual(a.best({n:{0:3,1:2,2:2} for n in a.TRAIN}),1)
        self.assertEqual(a.best({n:{0:2,1:2,2:2} for n in a.TRAIN}),0)
    def test_unidentifiable_uses_stock(self):
        self.assertEqual(a.score([],a.TRAIN),{k:0 for k in a.FAMILIES})
