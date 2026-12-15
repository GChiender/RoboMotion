import unittest
import numpy as np
from s2r_traction.speed_eval import pair_bounds,estimates,vector_rmse
from s2r_traction.speed import bound

class Evidence(unittest.TestCase):
    def test_vector(self):
        self.assertEqual(5,vector_rmse(np.array([[3,4,0],[0,5,0]])))
    def test_pairs(self):
        rng=np.random.default_rng(34)
        p,r,m=rng.normal(size=(200,4,3)),rng.random((200,4)),rng.random((200,4))<.7
        np.testing.assert_allclose(pair_bounds(p,r,m),[bound(*a) for a in zip(p,r,m)],equal_nan=True)
    def test_causal_prefix(self):
        t=np.arange(20,dtype=np.int64)*5000000
        q=np.arange(60)//3
        a=np.ones((20,3)); c=np.ones((60,3))
        expected=estimates(t[:10],a[:10],q[:30],dict(com=c[:30],roll=c[:30]))
        a[10:]=-200.
        c[30:]=-100.
        actual=estimates(t,a,q,dict(com=c,roll=c))
        for key in expected:np.testing.assert_array_equal(expected[key],actual[key][:30])
