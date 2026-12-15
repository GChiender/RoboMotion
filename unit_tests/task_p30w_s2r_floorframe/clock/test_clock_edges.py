import numpy as np
import unittest
from s2r_floorframe.clock_math import MS,changes,alone

class Edges(unittest.TestCase):
    def setUp(self):self.x=np.zeros((42,16,6))
    def test_none(self):self.assertFalse(changes(self.x).any())
    def test_axis(self):
        self.x[10:,4,3]=5
        self.assertEqual(np.flatnonzero(changes(self.x)).tolist(),[9])
        self.assertEqual(changes(self.x)[9],16)
    def test_more(self):
        self.x[10:,[0,15],:]=2
        self.assertEqual(changes(self.x)[9],32769)
    def test_bad(self):
        with self.assertRaises(ValueError):changes(self.x[:,:15])
    def test_nan(self):
        self.x[0,2,2]=np.nan
        with self.assertRaises(ValueError):changes(self.x)
    def test_signed(self):
        self.x[:2]*=-1
        self.assertFalse(changes(self.x).any())

class Solo(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(62,dtype='i8')*2*MS
        self.h=np.arange(159,221)%200
        self.mask=np.zeros(62,dtype=int);self.mask[22]=4
    def calc(self):return tuple(x.tolist() for x in alone(self.t,self.h,self.mask))
    def test_ok(self):self.assertEqual(self.calc(),([22],[22],[22]))
    def test_before(self):
        self.mask[7]=3
        self.assertEqual(self.calc(),([22],[],[]))
    def test_next(self):
        self.mask[32]=3
        self.assertEqual(self.calc(),([22],[],[]))
    def test_after(self):
        self.mask[33]=3
        self.assertEqual(self.calc(),([22],[22],[22]))
    def test_repeat(self):
        self.mask[27]=4
        self.assertEqual(self.calc(),([22,27],[22,27],[]))
    def test_missing(self):
        self.h[19]+=1
        self.assertEqual(self.calc(),([22],[],[]))
    def test_short(self):
        self.mask[60]=1
        self.assertEqual(self.calc(),([22,60],[22],[22]))
    def test_gap(self):
        self.t[27:]+=4*MS
        self.assertEqual(self.calc(),([22],[],[]))
    def test_order(self):
        self.t[1]=-1
        with self.assertRaises(ValueError):self.calc()
