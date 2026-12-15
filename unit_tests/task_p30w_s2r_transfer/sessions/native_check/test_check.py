import unittest
import numpy as np
from check import detect,pair

class Native(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-40,44,2,dtype=np.int64)*10**6+1797070619595497341
        self.a=int(self.t[20])
        self.signal=np.zeros((len(self.t),2))
        self.cmd=np.array([[0,0,-1,0,0,50],[0,0,0,0,0,50]],float)

    def test_spike(self):
        self.signal[[21,24,25,26],1]=.021
        d=detect(self.t,self.signal,self.a,self.cmd)
        self.assertEqual((d['delay_ms'],d['confirmation_ns']-self.a),(8.,12000000))

    def test_negative(self):
        self.signal[23:26,1]=-.021
        self.assertEqual(detect(self.t,self.signal,self.a,self.cmd)['status'],'opposite_motion')

    def test_insufficient(self):
        self.signal[-2:,1]=.08
        self.assertEqual(detect(self.t,self.signal,self.a,self.cmd)['status'],'truncated')

    def test_exact_ns(self):
        def p(b):
            return dict(status='estimated',interval_ms=[b-2,b],channel='dq',
                        command_effort_change_nm_at_baseline=2.)
        self.assertTrue(pair(p(8.),p(6.))['interval_within_4ms'])
        self.assertFalse(pair(p(8.000001),p(6.))['interval_within_4ms'])
