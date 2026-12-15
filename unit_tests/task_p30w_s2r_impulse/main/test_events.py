import unittest
import numpy as np
from s2r_impulse.isolate import onset
from s2r_impulse.join import align
from s2r_impulse.motor import Filter
from s2r_impulse.segment import MS
from s2r_impulse.routes import schedule

class Contrast(unittest.TestCase):
    def test_signed_time(self):
        clock=np.array([-1,1,3,5,7,9,11,13,15,17])*MS
        x=np.array([1,1,.05,-.02,-.2,-.1,0,0,1,1])
        self.assertIsNone(onset(clock,x,1))
        self.assertEqual(onset(clock,x,-1),7*MS)
    def test_corner(self):
        t=np.array([0,1,3,8,12,14,16])*MS
        self.assertIsNone(onset(t,np.array([0,0,.05,.05,0,.1,.12]),1))
    def test_event_keys(self):
        row=dict(clip='D7',axis='RR',event_ns='5',lag='4')
        meter=dict(clip='D7',axis='RR',event_ns='6')
        with self.assertRaises(ValueError):list(align([row], [meter]))
    def test_two_copies(self):
        row=dict(clip='D7',axis='RR',event_ns='5',lag='4')
        with self.assertRaises(ValueError):list(align([row,row],[row]))
    def test_reset_state(self):
        f=Filter(4)
        a=np.ones(4)
        f.step(a)
        a[:]=-1
        self.assertTrue((f.step(a)>0).all())
    def test_clip(self):
        f=Filter(2,True)
        for force in (-60,60,60,-60,60):
            self.assertTrue((abs(f.step(np.full(4,force)))<=60.).all())
