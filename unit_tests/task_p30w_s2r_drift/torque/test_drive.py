import unittest
import numpy as np
from s2r_drift import torque as t
class Drive(unittest.TestCase):
    def test_equivalence(self):
        for x in [.5,1.,2.]:
            g,a,d,f=t.physical(x)
            self.assertAlmostEqual((g*3-d*2-f)/(a+t.I),(3-.1-.45)/(.015+t.I))
    def test_gain_zero(self):
        with self.assertRaises(ValueError):t.physical(0)
    def test_transient(self):
        y=t.readout(np.array([1.,3.,3.]),np.array([0.,1.,1.]),.25,.5)
        np.testing.assert_array_equal(y,[1.75,3.])
    def test_selection(self):
        x=np.ones((3,2,3));x[1,0,0]=.5;x[1,1,0]=1.1
        self.assertEqual(t.choose({k:x for k in t.TRAIN}),(0,1))
    def test_scope(self):
        with self.assertRaises(ValueError):t.choose(dict(D2=None))
