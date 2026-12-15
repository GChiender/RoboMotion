import unittest
import numpy as np
from s2r_wheelphase.phase_math import MS,preceding,crossing
class Local(unittest.TestCase):
    def setUp(self):self.t=np.arange(-100,101,5)
    def test_ramp(self):self.assertEqual(crossing(self.t,self.t.astype(float)-2),(1,5))
    def test_down(self):self.assertEqual(crossing(self.t,-self.t),(0,None))
    def test_many(self):self.assertEqual(crossing(self.t,np.sin((self.t+10)*np.pi/20)),(3,None))
    def test_far(self):self.assertEqual(crossing(self.t,self.t-70),(0,None))
    def test_tie(self):self.assertEqual(crossing(self.t,self.t.astype(float)),(1,0))
    def test_broken(self):
        with self.assertRaises(ValueError):crossing(self.t[::-1],self.t)
    def test_short(self):
        with self.assertRaises(ValueError):crossing(self.t[6:],self.t[6:])
    def test_prior(self):self.assertEqual(preceding(self.t*MS,np.ones(41),.2,0),-100*MS)
    def test_absent(self):self.assertIsNone(preceding(self.t*MS,-np.ones(41),1,0))
    def test_zero_start(self):self.assertEqual(preceding(self.t*MS,(self.t>=0).astype(float),.5,0),0)
    def test_change(self):self.assertEqual(preceding(self.t*MS,np.sign(self.t-1),.2,0),-100*MS)
    def test_spike(self):self.assertIsNone(preceding(self.t*MS,np.abs(self.t)<15,.2,0))
