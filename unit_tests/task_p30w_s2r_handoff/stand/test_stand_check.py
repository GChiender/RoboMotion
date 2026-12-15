import unittest
import numpy as np
from s2r_handoff import stand_check as c

class TestCheck(unittest.TestCase):
    def test_tail_includes_exact_2500ms(self):
        z=np.zeros((5001,17));z[0,8]=.010001
        self.assertFalse(c.still(z))
        z[0,8]=.01;z[1,11]=.05
        self.assertTrue(c.still(z))
        self.assertFalse(c.still(z[1:]))
        z[1,10]=.001
        self.assertFalse(c.still(z))
    def test_ground_time(self):
        a=np.array([1.,2.,3.,5.])
        self.assertFalse(c.matches(a,5,60.5))
        self.assertTrue(c.matches(a,2,41.))
        self.assertTrue(c.matches(a,5,None))
        self.assertFalse(c.matches(a,2,40.))
    def test_shape(self):
        r=np.zeros((4,6));r[:,-2:]=[5,60];r[:,3]=8;r[:,0]=np.arange(4.)
        c.wheels(np.array([r,r]),np.arange(4.),'zero')
        r[0,-2]=4
        with self.assertRaises(ValueError):c.wheels(np.array([r]),np.arange(4.),'zero')
