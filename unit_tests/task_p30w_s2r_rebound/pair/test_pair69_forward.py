from unittest import TestCase
from s2r_rebound.pair_forward import integrate
from s2r_rebound.pair_history import yaw,M
import numpy as np
class Advance(TestCase):
    q=np.array([0.,0.,0.,1.])
    t=np.array([0,M*10,M*20])
    w=np.radians([[0.,0.,100.],[0.,0.,100.],[0.,0.,300.]])
    def test_fractional_start(self):
        self.assertAlmostEqual(yaw(integrate(self.q,self.t,self.w,5*M,1)),.5)
    def test_uses_trapezoid(self):
        self.assertAlmostEqual(yaw(integrate(self.q,self.t,self.w,0,2)),3.)
    def test_no_future(self):
        w=self.w.copy()
        w[-1]=np.nan
        self.assertAlmostEqual(yaw(integrate(self.q,self.t,w,0,1)),1.)
    def test_outage(self):
        with self.assertRaises(ValueError):integrate(self.q,self.t*2,self.w,0,1)
    def test_negative_age(self):
        with self.assertRaises(ValueError):integrate(self.q,self.t,self.w,11*M,1)
