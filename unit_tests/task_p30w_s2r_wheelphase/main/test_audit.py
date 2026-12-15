import numpy as np
import unittest
from s2r_wheelphase.audit import vanish,landed
class TestBrake(unittest.TestCase):
    def test_relative(self):
        v=np.array([1.,.01,0,0,0,0])
        self.assertEqual(vanish(v,[0,.051,0,0,0,0],3),4)
    def test_short(self):
        self.assertIsNone(vanish([0]*24,[0]*24,25))
    def test_gap(self):
        with self.assertRaises(ValueError):vanish([0,np.nan,0],[0]*3,2)
    def test_lengths(self):
        with self.assertRaises(ValueError):vanish([0]*2,[0]*3,2)
    def test_no_reverse(self):
        v=np.zeros((32,3));v[0,1]=1;v[-1,0]=.02
        with self.assertRaises(ValueError):landed(v)
    def test_ramp(self):
        v=np.zeros((4,3));v[0,0]=.12;v[1,0]=.04
        self.assertEqual(landed(v),2)
    def test_never(self):
        with self.assertRaises(ValueError):landed(np.ones((4,3)))
