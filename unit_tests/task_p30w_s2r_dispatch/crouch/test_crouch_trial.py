import unittest
import numpy as np
from s2r_dispatch import crouch_trial as run

class TestCrouchTrial(unittest.TestCase):
    def test_release(self):
        k=run.permit
        signals=np.ones((101,5))
        g=np.ones(10)
        self.assertTrue(k(signals,g))
        self.assertFalse(k(signals[1:],g))
        self.assertFalse(k(signals,g[1:]))
        for c in range(5):
            bad=signals.copy()
            bad[4,c]=0
            self.assertFalse(k(bad,g))
        g[2]=0
        self.assertFalse(k(signals,g))

    def test_delay_switch(self):
        t=np.array([-10000000,0,2000000],dtype='i8')
        lag=np.array([0,8,11])
        idx=run.active(t,np.arange(13)*500000,lag)
        self.assertEqual(tuple(idx[0]),(1,0,0))
        self.assertEqual(tuple(idx[8]),(2,1,0))
        self.assertEqual(tuple(idx[11]),(2,1,1))

    def test_agreement(self):
        legs=np.zeros(12)
        wheels=np.zeros(4)
        gyro=np.zeros(3)
        self.assertTrue(run.gate(legs,wheels,gyro,1.,3.))
        self.assertFalse(run.gate(legs,wheels,gyro,1.,3.01))
        legs[-1]=.021
        self.assertFalse(run.gate(legs,wheels,gyro,0.,0.))

    def test_quat(self):
        s=np.zeros((2,13));s[0,3]=1;s[1,4]=1
        np.testing.assert_allclose(run.up(s[:,3:7]),[[0,0,1],[0,0,-1]])
