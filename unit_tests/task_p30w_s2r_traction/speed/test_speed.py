import unittest
import numpy as np
from s2r_traction.speed import causal,integral,bound,anchor,rotate


class Observers(unittest.TestCase):
    def test_linear(self):
        x=np.arange(20)*5000000
        a=np.tile([1.,-1.,2.],(20,1))
        np.testing.assert_allclose(integral(x,a,None),x[:,None]*a*1e-9)
        v=integral(x,a,.05)
        self.assertLess(v[-1,0],.05)
        a[9:]+=20.
        np.testing.assert_array_equal(v[:9],integral(x,a,.05)[:9])
    def test_no_lookahead(self):
        t=np.arange(6)*5000000
        r=causal(t,t+7000000,np.array([21000000,28000000]),np.array([21000000,29000000]))
        np.testing.assert_array_equal(r,[2,4])
        with self.assertRaises(ValueError):causal(t,t,t[:1]-1,t[:1])
    def test_lower(self):
        p=np.array([[0.,0.,0.],[.3,.4,1.],[0.,0.,0.],[9.,9.,9.]])
        self.assertAlmostEqual(bound(p,np.array([.03,.07,.04,0.]),np.array([1,1,0,0],bool)),.2)
        self.assertTrue(np.isnan(bound(p,np.zeros(4),np.array([1,0,0,0],bool))))
    def test_rotation(self):
        q=np.array([[0.,0.,1.,1.],[0.,0.,-.5,-.5]])
        expected=np.tile([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],(2,1,1))
        np.testing.assert_allclose(rotate(q),expected,atol=1e-12)
    def test_stationary(self):
        t=np.arange(0,3000,5)*1000000; u=np.arange(0,3000,2)*1000000
        a=np.zeros((len(t),10));a[:,2]=9.81;a[:,9]=1
        state=np.zeros((len(u),16,8));state[:,:,5]=4096
        state[u>=2200000000,:,1]=1.
        x=anchor(t,a,u,state,2600000000)
        self.assertEqual(x,2200000000)
