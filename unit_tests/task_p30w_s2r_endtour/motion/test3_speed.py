import unittest
import numpy as np
from s2r_endtour.motion import speed,MS
class Velocity(unittest.TestCase):
    def setUp(self):
        self.t=MS*np.array([10,14,20,24,30])
        self.f=np.broadcast_to([0.,4.,2.,0.],(5,4)).copy()
        self.z=np.zeros(5)
        self.v=np.broadcast_to([3.,-.2,-.5,1.],(5,4)).copy()
    def test_force_weighting(self):
        self.assertAlmostEqual(speed(self.t,self.z,self.v,self.f),.30)
        self.assertAlmostEqual(speed(self.t,self.z,self.v,1.e4*self.f),.30)
    def test_acceleration(self):
        t=(self.t-self.t[0])/1.e9
        self.assertAlmostEqual(speed(self.t,self.z+3.,self.v-3.*t[:,None],self.f),.36)
    def test_trapezoid(self):
        self.v[:,:]=0.;self.v[2,1]=-1.
        self.assertAlmostEqual(speed(self.t,self.z,self.v,self.f),.25*2/3)
        self.assertEqual(speed(self.t,self.z,self.v*0,self.f),0.)
    def test_no_load(self):
        for f in [self.f*0,self.f*-1,self.f[:4]]:
            with self.assertRaises(ValueError):speed(self.t,self.z,self.v,f)
        self.z[-1]=np.nan
        with self.assertRaises(ValueError):speed(self.t,self.z,self.v,self.f)
