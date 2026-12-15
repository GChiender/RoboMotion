import unittest
import numpy as np
from s2r_wheelphase.vision_trigger import trigger, packet

class Timing(unittest.TestCase):
    def setUp(self):
        self.control=np.zeros((6,8))
        self.control[:,0]=np.arange(100,220,20)
        self.control[1:,2]=.12
        self.sensors=np.zeros((6,12))
        self.sensors[:,0]=self.control[:,0]+20
        self.sensors[:,1]=[0.,.1,.2,.253,.3,.35]
        self.box=[1.,-.05,1.1,.05,1.]

    def test_boundary(self):
        move,close,gap=trigger(self.control,self.sensors,self.box)
        self.assertEqual((move,close),(140,180))
        self.assertAlmostEqual(gap,.25)
    def test_turn(self):
        self.sensors[:,3]=np.pi/2
        self.assertEqual(trigger(self.control,self.sensors,self.box)[:2],(140,-1))
    def test_behind(self):
        self.sensors[:,3]=np.pi
        self.assertEqual(trigger(self.control,self.sensors,self.box)[:2],(140,-1))
    def test_no_motion(self):
        self.control[:,2]=.119
        self.assertEqual(trigger(self.control,self.sensors,self.box),(-1,-1,-1.))
    def test_misaligned(self):
        self.sensors[2,0]+=20
        with self.assertRaises(ValueError):trigger(self.control,self.sensors,self.box)
    def test_timing(self):
        self.assertEqual(packet(601),(620,640))
        self.assertEqual(packet(600),(600,620))
        self.assertEqual(packet(-1),(-1,-1))
