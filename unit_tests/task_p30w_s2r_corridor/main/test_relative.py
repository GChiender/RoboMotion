import unittest
import numpy as np
from s2r_corridor.relative import Relative

class RelativeHold(unittest.TestCase):
    def setUp(self):
        self.m=Relative('ramp')
        self.u=np.zeros((16,6));self.u[-4:,4:]=[12,60]
        self.u[:12]=1.

    def step(self,v=.1,c=0.,q=12.5):
        return self.m.apply(np.array([c,0.,0.]),np.full(4,q),np.array([v,-v,0.,v]),self.u)

    def test_minimum_wait(self):
        for _ in range(4):np.testing.assert_equal(self.step(),self.u)
        self.step(.151)
        for _ in range(5):np.testing.assert_equal(self.step(),self.u)
        self.assertLess(self.step()[-1,2],0)

    def test_deadband(self):
        for _ in range(20):np.testing.assert_equal(self.step(.001984),self.u)

    def test_bounds(self):
        for _ in range(100):r=self.step()
        np.testing.assert_allclose(r[-4:,2],[-1.2,1.2,0.,-1.2])
        np.testing.assert_equal(r[:12],self.u[:12])
        np.testing.assert_equal(r[-4:,[0,1,3,4,5]],self.u[-4:,[0,1,3,4,5]])
        self.assertFalse(self.u[-4:,2].any())

    def test_departure(self):
        for _ in range(20):self.step()
        self.assertGreater(self.step()[-3,2],0.)
        np.testing.assert_equal(self.step(c=.0001),self.u)
        np.testing.assert_equal(self.step(),self.u)

    def test_reference(self):
        for _ in range(10):r=self.step(q=5.)
        self.assertGreater(r[-1,3],0.)
        self.assertEqual(r[-1,2],0.)

    def test_bad_reading(self):
        with self.assertRaises(ValueError):self.step(float('nan'))
