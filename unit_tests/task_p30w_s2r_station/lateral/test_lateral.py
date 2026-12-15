import unittest
import numpy as np
from s2r_station import lateral_math as lm

class TestLateral(unittest.TestCase):
    def test_same_clock_is_causal(self):
        out=lm.held(np.array([2,6,10]),np.array([1,2,3]),np.array([3,5,6]),4)
        np.testing.assert_array_equal(out,[1,1,2])
        for bad in [1,15]:
            with self.assertRaises(ValueError):
                lm.held(np.array([2,6,10]),np.array([1,2,3]),np.array([bad]),4)

    def test_causal_grid(self):
        self.assertEqual(lm.causal_grid(-1,0),19_999_999)
        self.assertEqual(lm.causal_grid(5,0),5)

    def test_delta_uses_two_brackets(self):
        a=dict(status='observed',lo_ms=100,hi_ms=102)
        b=dict(status='observed',lo_ms=105,hi_ms=107)
        self.assertEqual(lm.compare(a,b),(3,7,5,'uncertain'))
        self.assertEqual(lm.compare(a,a),(-2,2,0,'within'))
        self.assertEqual(lm.compare(a,dict(status='failure')),(None,None,None,'unknown'))
        self.assertEqual(lm.compare(dict(a,hi_ms=100),b),(5,7,7,'outside'))

    def test_native_three(self):
        t=np.arange(0,801,10)*1_000_000
        q=np.zeros((len(t),12))
        q[62:64,1]=.023
        q[67:70,11]=.021
        r=lm.leg(t,q,600_000_000,790_000_000)
        self.assertEqual((r['lo_ms'],r['hi_ms'],r['confirm_ms']),(60,70,90))
        q[33,0]=.03
        self.assertEqual(lm.leg(t,q,600_000_000,790_000_000)['status'],'active_baseline')

    def test_threshold_sensitivity_is_pre_switch(self):
        t=np.arange(-32,81,2)*1_000_000
        dq=np.zeros((len(t),4))
        dq[t>=10_000_000,2]=.06
        dq[t>=36_000_000,1]=.25
        self.assertEqual(lm.wheels(t,dq,0,40_000_000,.05)['hi_ms'],10)
        self.assertEqual(lm.wheels(t,dq,0,40_000_000,.1)['status'],'unconfirmed')
        self.assertEqual(lm.wheels(t,dq,0,42_000_000,.2)['hi_ms'],36)
