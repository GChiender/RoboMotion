import unittest
import numpy as np
from s2r_firstdiv.long_supplement import align,mean_torque
M=1000000
class Causal(unittest.TestCase):
    def setUp(self):
        self.t=2**60+np.arange(1000)*5*M
        self.q=np.zeros(16)
        self.v=np.zeros(16)
    def trial(self,mode='all3',k=0):
        return mean_torque(self.q,self.v,np.zeros(16),20.,5.,mode,k)
    def test_irregular(self):
        self.t[200]+=12000
        self.assertEqual(align(self.t,self.t[300],500),(200,999))
    def test_exact(self):
        self.assertEqual(align(self.t,self.t[300],500),(200,1000))
    def test_past(self):
        with self.assertRaises(ValueError):align(self.t,self.t[102],500)
    def test_negative(self):
        with self.assertRaises(ValueError):align(self.t,self.t[200],-500)
    def test_mean(self):
        self.q[4]=.4
        np.testing.assert_allclose(self.trial(),np.repeat([0,-2,0,0],4))
    def test_twist(self):
        self.q[:4]=[1,-1,-1,1]
        np.testing.assert_allclose(self.trial(),0.)
    def test_only_rate(self):
        self.q[:12]=1
        self.v[8:]=2
        np.testing.assert_allclose(self.trial('damping'),np.repeat([0,0,-10,0],4))
    def test_only_angle(self):
        self.q[4:]=-.15
        self.v[:12]=3.
        np.testing.assert_allclose(self.trial('stiffness'),np.repeat([0,3,3,0],4))
    def test_only_arm(self):
        self.q[:]=.1
        for j,k in enumerate(['hip','thigh','calf']):
            val=self.trial(k)
            self.assertEqual(sum(val),-8.)
            np.testing.assert_allclose(val[j*4:j*4+4],-2.)
    def test_stop(self):
        self.q[:]=2.
        np.testing.assert_allclose(self.trial('short',960),0.)
        np.testing.assert_allclose(self.trial('short',940),np.repeat([-10,-10,-10,0],4))
    def test_unknown(self):
        with self.assertRaises(ValueError):self.trial('reference')
