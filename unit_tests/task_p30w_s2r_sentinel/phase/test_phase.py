import unittest
import numpy as np
from s2r_sentinel import phase_math as p


class Causal(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-20.,21.,2.)
        self.x=np.abs(self.t)[:,None]
    def test_shift(self):
        y=np.abs(self.t-2)[:,None]
        self.assertAlmostEqual(p.error(self.t,self.x,y,2,-8,8)[0],0)
        self.assertGreater(p.error(self.t,self.x,y,-2,-8,8)[0],3)
    def test_integral(self):
        np.testing.assert_allclose(p.error(self.t,self.x,self.x*0,0,-3,3),[np.sqrt(3)])
    def test_gap(self):
        with self.assertRaises(ValueError):p.error(self.t[::3],self.x[::3],self.x[::3],0,-8,8)
    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):p.error(self.t,self.x,self.x,-2,-19,8)
    def test_single_offset(self):
        self.assertEqual(p.offset([-1,0,1],[[2,0,2],[0,2,0]]),0)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):p.offset([-1,0],[[2,np.nan]])


class Continuous(unittest.TestCase):
    def test_contact_inverse(self):
        np.testing.assert_allclose(p.inverse(-.95,1.9,0),(-1,2))
        np.testing.assert_allclose(p.inverse(1.05,2.85,0),(1,3))
    def test_isolated(self):
        self.assertEqual(p.solve([(-2,2,1,0,0)],-1,0),[(0.,0.)])
    def test_split(self):
        np.testing.assert_allclose(p.solve([(-2,2,1,0,0)],.25,1),[(-1,-.5),(.5,1)])
    def test_constant(self):
        self.assertEqual(p.solve([(-2,0,0,0,1),(0,2,0,0,1)],1,1),[(-2,2)])
    def test_non_integer(self):
        np.testing.assert_allclose(p.solve([(-2,2,0,2,1)],2.4,2.6),[(.7,.8)])
    def test_touch(self):
        self.assertEqual(p.joint([(0.,1.)],[(1.,2.)]),[(1.,1.)])
    def test_exclude(self):
        self.assertEqual(p.joint([(-4.,.3)],[(.31,4.)]),[])
    def test_knot(self):
        t=np.arange(30.,102.,2.)
        pieces=p.curve(t,np.abs(t-50),4)
        self.assertGreaterEqual(len(pieces),4)
        for lo,hi,a,b,c in pieces:
            for x in np.linspace(lo,hi,7):
                self.assertAlmostEqual(a*x*x+b*x+c,((30+x)**2+np.sign(-x)*x*x)/60)
