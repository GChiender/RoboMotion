import unittest
import numpy as np
from s2r_sentinel import phase_math as m


class Prefix(unittest.TestCase):
    def setUp(self):
        self.t=np.array([-6.,-4.,-2.])
        self.clock=np.array([-10.,-8.,-6.,-4.,-2.])
        self.inputs={'D1':[[2,1,1],[2,1,0]],'C1':[[2,2,2],[2,1,0]]}
    def test_inclusive(self):
        np.testing.assert_array_equal(m.observation(self.t,self.clock,2),[1,2,3])
    def test_between(self):
        np.testing.assert_array_equal(m.observation(self.t,self.clock,.25),[1,2,3])
    def test_future(self):
        with self.assertRaises(ValueError):m.observation(self.t,self.clock,-.5)
    def test_cutoff(self):
        with self.assertRaises(ValueError):m.observation(self.t+2,self.clock,1)
    def test_missing(self):
        with self.assertRaises(ValueError):m.observation(self.t,self.clock,5)
    def test_review(self):
        with self.assertRaises(ValueError):m.lock([-1,0,1],self.inputs,['C1'])
    def test_shape(self):
        with self.assertRaises(ValueError):m.lock([-1,0],self.inputs,['C1','D1'])
    def test_select(self):
        self.assertEqual(m.lock([-1,0,1],self.inputs,['C1','D1']),[0,1])
