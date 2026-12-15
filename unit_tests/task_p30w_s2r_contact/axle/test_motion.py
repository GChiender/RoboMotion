import numpy as np
import unittest
from s2r_contact import base_motion as m


class Estimate(unittest.TestCase):
    def test_constrained(self):
        a=np.tile([1.,0.,0.],(4,1))
        v=np.tile([1.,9.,2.],(4,1))
        h=np.array([0.,0.,.1,.2]);v[3]=100.
        np.testing.assert_allclose(m.solve(a,v,h,'roll'),[-1.,0.,0.])
        np.testing.assert_allclose(m.solve(a,v,h,'up'),[0.,0.,-2.])
    def test_degenerate(self):
        a=np.array([[1.,.001,0.],[1.,0.,0.]])
        v=np.array([[1.,0.,-.3],[-1.,0.,-.7]])
        self.assertLess(np.linalg.norm(m.solve(a,v,np.zeros(2),'roll')),1.)
    def test_negative_load(self):
        self.assertFalse(m.strict(np.array([-111.,50.]),np.array([0.,1.])))
        self.assertTrue(m.strict(np.array([-10.,50.]),np.array([0.,1.])))
