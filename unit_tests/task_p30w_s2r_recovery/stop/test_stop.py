import math,unittest
import numpy as np
from s2r_recovery.stop_hold import controller

def step(c,degrees,goal=0.,cmd=0.,pos=13.):
    raw=np.zeros((16,6))
    raw[-4:,4:]=[12.,60.]
    c.observe(0.,0.,math.radians(degrees),[0.,0.],math.radians(goal))
    return c.apply(np.array([cmd,0.,0.]),np.full(4,pos),np.zeros(4),raw)[-4:,2]

class Early(unittest.TestCase):
    def test_predict_before_alarm(self):
        c=controller()('ramp')
        for h in range(5):
            self.assertFalse(step(c,-h*.2).any())
        self.assertEqual(step(c,-1.).tolist(),[-.12,.12,-.12,.12])

from s2r_recovery.stop_posture import posture

def drive(c,heading,cmd=0.):
    raw=np.zeros((16,6))
    raw[-4:,4:]=[12.,60.]
    c.observe(0.,0.,math.radians(heading),[0.,0.],0.)
    return c.apply(np.array([cmd,0.,0.]),np.full(4,13.),np.zeros(4),raw)

class Balance(unittest.TestCase):
    def test_hips_after_trigger(self):
        c=posture()('ramp')
        for h in range(8):
            self.assertFalse(drive(c,-h*.45)[:12].any())
        self.assertEqual(drive(c,-3.6)[:4,0].tolist(),[-.002,-.002,.002,.002])

from s2r_recovery import stop_hold,stop_extension,stop_score

class Constraints(unittest.TestCase):
    def test_imminent(self):
        self.assertFalse(stop_hold.imminent(0.,0.,-.005,0.))
        self.assertFalse(stop_hold.imminent(0.,0.,-.1,-.12))
        self.assertFalse(stop_hold.imminent(0.,0.,-.1,-.099))
        self.assertFalse(stop_hold.imminent(0.,-.1,-.08,0.))
        self.assertFalse(stop_hold.imminent(0.,.2,-.1,0.))
        self.assertTrue(stop_hold.imminent(-math.pi,math.pi,math.pi-.1,-math.pi))
    def test_invalid_odometry(self):
        c=posture()('ramp')
        with self.assertRaises(ValueError):drive(c,float('nan'))
    def test_no_release_authority(self):
        c=posture()('ramp')
        for h in range(9):drive(c,-h*.45)
        with self.assertRaises(ValueError):drive(c,-3.6,.02)
    def test_release(self):
        c=posture(release=True,strong=True)('ramp')
        for h in range(9):drive(c,-h*.45)
        targets=np.array([drive(c,-6.)[0,0] for _ in range(160)])
        self.assertAlmostEqual(float(targets.min()),-.06)
        self.assertFalse(targets[149:].any())
        self.assertLessEqual(abs(np.diff(targets)).max(),.00200001)
    def test_extension(self):
        c=stop_extension.widened()('ramp')
        for h in range(9):drive(c,h*.45)
        out=np.array([drive(c,10.)[:4,0] for _ in range(100)])
        self.assertEqual(out[-1].tolist(),[.085,.085,-.085,-.085])
    def test_zero_only(self):
        c=posture()('ramp')
        for _ in range(150):self.assertFalse(drive(c,0.).any() and c.shift!=0)
    def test_contact_guard(self):
        with self.assertRaises(ValueError):stop_score.contact(np.array([[1.,0.,1.]]),.1)
    def test_contact_projection(self):
        a=math.radians(2.25)
        result=stop_score.contact(np.array([[math.sin(a),0.,math.cos(a)]]),.1)
        self.assertAlmostEqual(result['cap_Ns'],.1)
        self.assertAlmostEqual(result['uphill_Ns'],0.)
    def test_shift_reference(self):
        series=np.zeros(200)
        series[22:]=-.2
        off=stop_score.shift(series,0.,'unwind')
        self.assertEqual(off[21],0.)
        self.assertEqual(off[22],.002)
        self.assertEqual(off[141],.06)
        self.assertAlmostEqual(off[142],.058)
        self.assertFalse(off[171:].any())
    def test_no_rollover(self):
        with self.assertRaises(ValueError):stop_score.shift(np.zeros(160),0.,'bad')
