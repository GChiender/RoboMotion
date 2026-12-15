import unittest
import numpy as np
from s2r_traction import steer


class Steering(unittest.TestCase):
    def test_phase_before_only(self):
        t=np.arange(-2000,250,2,dtype=np.int64)*1000000-320000
        x=np.zeros((len(t),16,7))
        x[:,:,1]=(np.arange(len(t))[:,None]//10)
        self.assertEqual(steer.before(t,x,0),-2000000)
        x[t>0]=999.
        self.assertEqual(steer.before(t,x,0),-2000000)
    def test_empty(self):
        with self.assertRaises(ValueError):steer.before(np.arange(30),np.zeros((30,16,7)),20)
    def test_single_yaw(self):
        x=np.zeros((8,3));x[1:5,2]=.18
        t=np.arange(8)
        self.assertEqual(steer.edges(t,x),(1,5))
        x[2,0]=.01
        with self.assertRaises(ValueError):steer.edges(t,x)
    def test_direction(self):
        x=np.zeros((8,3));x[1:5,2]=.18;x[3,2]=-.18
        with self.assertRaises(ValueError):steer.edges(np.arange(8),x)
