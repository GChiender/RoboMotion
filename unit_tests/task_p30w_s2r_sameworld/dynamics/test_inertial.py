import unittest
import numpy as np
from s2r_sameworld.dynamics_inertial import speed

class Acceleration(unittest.TestCase):
    def setUp(self):
        self.t=1797045000000000000+np.array([0,6,13,18,21,27,33,37,42])*10**6
        self.x=(self.t-self.t[-1])*1.e-9
        self.a=7.+110*self.x
        self.h=.53-.3*self.x+3.5*self.x**2+(110/6)*self.x**3
    def test_jerk(self):
        v,e,r=speed(self.t,self.h,self.a)
        self.assertAlmostEqual(v,-.3,places=11)
        self.assertLess(e,1.e-12)
        self.assertLess(r,1.e-12)
    def test_zero(self):
        v,e,r=speed(self.t,self.h,self.a*0)
        a,b=np.polyfit(self.x,self.h,1)
        diff=self.h-a*self.x-b
        self.assertAlmostEqual(v,a,places=11)
        self.assertAlmostEqual(e,float(np.sqrt(np.mean(diff*diff))),places=11)
        self.assertAlmostEqual(r,float(np.ptp(diff)),places=11)
    def test_invalid(self):
        for t,z,a in [(self.t,self.h,self.a[:3]),(self.t[::-1],self.h,self.a),
                      (self.t,self.h,np.full(9,np.inf)),(self.t,self.h*0,self.a),
                      (self.t[::2],self.h[::2],self.a[::2])]:
            with self.assertRaises(ValueError):speed(t,z,a)
