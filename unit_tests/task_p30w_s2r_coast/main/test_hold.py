import unittest
import numpy as np
from s2r_coast.hold import candidate
from s2r_arrival import pulse

class Holding(unittest.TestCase):
    def track(self,factory,angle,clipped=True):
        k=factory('ramp')
        m=np.zeros((16,6));m[-4:,-1]=60;m[-4:,4]=5
        out=[]
        for h in angle:
            k.observe(0.,0.,np.deg2rad(h),[0.,0.],0.)
            out.append(k.apply(np.zeros(3),np.full(4,12.5 if clipped else 0.),np.zeros(4),m)[-4:,2].copy())
        return np.array(out)
    def test_limited_outward(self):
        angles=np.r_[np.linspace(-1.,-5.,15),np.full(80,-5.)]
        u=self.track(candidate(100,True),angles)
        self.assertGreater(abs(u).max(),0.)
        self.assertLessEqual(abs(u).max(),1.2)
        self.assertLessEqual(abs(np.diff(u,axis=0)).max(),.12000001)
        self.assertFalse(u[-10:].any())
        np.testing.assert_array_equal(u,self.track(pulse.controller(),angles))
    def test_quiet(self):
        for values in (np.linspace(0.,-1.,20),np.linspace(-4.,-8.,20),np.linspace(2.,1.,20)):
            self.assertFalse(self.track(candidate(100,True),values).any())
    def test_unregistered(self):
        for age,sync in [(40,True),(100,False),(0,False)]:
            with self.assertRaises(ValueError):candidate(age,sync)
    def test_gapped_clock(self):
        from s2r_coast.proof import clock_check
        t=np.zeros((2,9)); t[1,0]=20.
        c=np.zeros((2,3));cap=np.zeros(2,bool)
        clock_check(t,t,cap,c)
        for x in [float('nan'),19.,40.]:
            t[1,0]=x
            with self.assertRaises(ValueError):clock_check(t,t,cap,c)
