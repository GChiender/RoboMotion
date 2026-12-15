import numpy as np
from unittest import TestCase
from s2r_mapshift.contact_impulse import proxy

class Impulse(TestCase):
    def setUp(self):
        self.t=np.arange(5,dtype=np.int64)*5000000
        self.zero=np.zeros(50)
    def test_balanced(self):
        f,s=proxy(self.t,self.zero,self.zero,self.zero+98.1,10.)
        self.assertAlmostEqual(f,98.1)
        self.assertAlmostEqual(s,98.1)
    def test_fraction(self):
        self.t[-1]+=250000
        force=1.*self.zero
        force[40]=81.
        f,s=proxy(self.t,self.zero,self.zero,force,1.)
        self.assertAlmostEqual(f,1.)
    def test_shifted(self):
        v=np.arange(50)*.0005
        f,s=proxy(self.t+4500000,2*v,2*v,self.zero+1.,1.)
        self.assertAlmostEqual(s,9.81+2+.029)
    def test_bound(self):
        for t in (self.t+5000000,self.t-1,self.t[::-1]):
            with self.assertRaises(ValueError):proxy(t,self.zero,self.zero,self.zero,10.)
