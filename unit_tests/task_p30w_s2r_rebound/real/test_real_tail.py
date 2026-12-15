import unittest
import numpy as np
from s2r_rebound.real_math import tail,bracket,orient_delta
M=1_000_000
class Tail(unittest.TestCase):
    def setUp(self):
        self.b=20*M
        self.t=np.arange(0,810,2)*M
        self.u=np.zeros((len(self.t),16,7));self.u[:,-4:,4]=5
        self.streams={'target':(self.t,self.u,4),'state':(self.t,None,4),'imu':(self.t,None,10)}
    def test_end(self):
        self.assertEqual(tail(self.b,770*M,self.streams),'next_command')
    def test_later(self):
        self.assertEqual(tail(self.b,771*M,self.streams),'ok')
    def test_short(self):
        self.streams['state']=(self.t[:-40],None,4)
        self.assertEqual(tail(self.b,None,self.streams),'short_state')
    def test_gap(self):
        self.streams['imu']=(np.delete(self.t,slice(212,217)),None,10)
        self.assertEqual(tail(self.b,None,self.streams),'gap_imu')
    def test_held(self):
        self.u[80,15,4]=3
        self.assertEqual(tail(self.b,None,self.streams),'invalid_hold')
    def test_velocity(self):
        self.u[175,14,1]=.1
        self.assertEqual(tail(self.b,None,self.streams),'invalid_hold')
    def test_cut(self):
        self.u[2,15,4]=3
        self.assertEqual(tail(self.b,None,self.streams),'ok')
    def test_bracket(self):
        self.assertEqual(bracket(18*M,20*M,19*M),(-1.,1.))
    def test_impossible(self):
        self.assertRaises(ValueError,bracket,18*M,17*M,19*M)
    def test_body(self):
        q=np.tile([0.,0.,0.,1.],(26,1))
        g=np.tile([0.,0.,.1],(26,1))
        self.assertAlmostEqual(orient_delta(q,np.arange(26)*5*M,g),np.degrees(.0125))
    def test_missing(self):
        q=np.tile([0.,0.,0.,1.],(26,1))
        g=np.tile([0.,0.,.1],(26,1))
        self.assertRaises(ValueError,orient_delta,q,np.arange(26)*11*M,g)
