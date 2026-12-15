import unittest as ut
import numpy as np
from s2r_hipphase.plant_math import seeds,MS

class Times(ut.TestCase):
    def setUp(self):
        self.i=np.arange(-9,505,5,dtype=np.int64)*MS
        self.t=np.arange(-10,510,2,dtype=np.int64)*MS
    def go(self,off=500):
        return seeds(self.i,self.t,self.t,0,off*MS)
    def test_alignment(self):
        self.assertEqual(self.go(),[(0,MS,0),(200*MS,201*MS,200*MS)])
    def test_exact_end(self):
        self.assertEqual(len(self.go(321)),1)
    def test_room_for_end(self):
        self.assertEqual(len(self.go(322)),2)
    def test_clock(self):
        self.i[3]=self.i[2]
        with self.assertRaises(ValueError):self.go()
    def test_gap(self):
        self.t=np.delete(self.t,[23,24])
        with self.assertRaises(ValueError):self.go()
    def test_missing_past(self):
        self.t=self.t[6:]
        with self.assertRaises(ValueError):self.go()
    def test_missing_end(self):
        self.i=self.i[:42]
        with self.assertRaises(ValueError):self.go()
    def test_no_complete(self):
        with self.assertRaises(ValueError):self.go(119)
