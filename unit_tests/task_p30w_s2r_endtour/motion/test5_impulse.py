import unittest
import numpy as np
from s2r_endtour.motion_impulse import support,integral
from s2r_endtour.motion import MS
class Impulse(unittest.TestCase):
    def setUp(self):
        self.t=MS*np.array([10,14,19,24,30],dtype=np.int64)
    def test_force(self):
        self.assertAlmostEqual(support(10.,.02,0.,0.),98.1)
        self.assertAlmostEqual(support(10.,.02,-.1962,0.),0.)
        self.assertAlmostEqual(support(10.,.02,-.2,.21),103.1)
    def test_accel(self):
        self.assertAlmostEqual(integral(self.t,(self.t-self.t[0])/MS),.2)
        self.assertAlmostEqual(integral(self.t,np.full(5,2.)),.04)
    def test_invalid(self):
        for x in (0.,-1.,float('nan')):
            with self.assertRaises(ValueError):support(10.,x,.01,.01)
            with self.assertRaises(ValueError):support(x,.02,.01,.01)
        with self.assertRaises(ValueError):integral(self.t[::-1],np.ones(5))
        with self.assertRaises(ValueError):integral(self.t[:-1],np.ones(4))
        with self.assertRaises(ValueError):integral(self.t,np.full(5,np.nan))
