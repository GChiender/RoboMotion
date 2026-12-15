import unittest
import numpy as np
from s2r_lighting import motion_math as m

class Motion(unittest.TestCase):
    def test_no_future_or_missing_pad_zero(self):
        t=np.array([10,20,50]);k,ok=m.asof(t,np.array([9,10,19,20,32,51]),10)
        self.assertEqual(k.tolist(),[-1,0,0,1,1,2])
        self.assertEqual(ok.tolist(),[False,True,True,True,False,True])
        with self.assertRaises(ValueError):m.asof(t[::-1],np.array([19]),10)
    def test_closed_interval_and_prior_match(self):
        t=np.array([1,5,10,12])
        self.assertEqual(m.bounds(t,2,10),(1,3))
        self.assertEqual(m.bounds(t,5,10),(1,3))
        with self.assertRaises(ValueError):m.bounds(t,10,5)
    def test_no_quiet_class_for_stale_or_command(self):
        self.assertEqual(m.mode(False,0,0,0,0,0,0),'unknown')
        self.assertEqual(m.mode(True,0,.03,.01,.08,0,0),'quiet')
        self.assertEqual(m.mode(True,-.1,.1,.01,.08,0,0),'turn')
        self.assertEqual(m.mode(True,0,0,.01,.08,.2,0),'other')
        self.assertEqual(m.mode(True,0,0,.01,.08,0,.2),'other')
    def test_preserve_labels(self):
        self.assertEqual(m.kind(1,1,0),'alarm')
        self.assertEqual(m.kind(2,2,0),'invalid')
        self.assertEqual(m.kind(0,2,1),'added')
        with self.assertRaises(ValueError):m.kind(2,0,0)
