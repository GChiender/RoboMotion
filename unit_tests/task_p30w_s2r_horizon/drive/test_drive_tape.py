import unittest
import numpy as np
from s2r_horizon import drive_tape as x
class Tape(unittest.TestCase):
    def setUp(self):
        self.start=1797070549680009599
        self.t=self.start+np.array([-1999999,0,1000001],dtype='int64')
    def test_equal(self):
        a=x.ids(self.t,self.start,np.array([0,2]),5)
        self.assertEqual(a.tolist(),[[1,0],[1,0],[1,1],[2,1],[2,1]])
    def test_wrap(self):
        with self.assertRaises(ValueError):x.ids(self.t,self.start,np.array([6]),1)
    def test_late(self):
        with self.assertRaises(ValueError):x.ids(self.t,self.start,np.array([0]),13)
    def test_order(self):
        with self.assertRaises(ValueError):x.ids(self.t[::-1],self.start,np.array([0]),2)
    def test_ints(self):
        with self.assertRaises(ValueError):x.ids(self.t.astype(float),self.start,np.array([0]),5)
