import unittest
import numpy as np
from s2r_floorframe.clock_chain import match,lag_range,bracket,fresh

class Match(unittest.TestCase):
    def setUp(self):
        self.x=[(11,b'a'),(12,b'b'),(15,b'b'),(18,b'c')]
    def call(self,u,t=14,r=4):return match(self.x,[(t,u)],r)[0]
    def test_unique(self):self.assertEqual(self.call(b'a'),0)
    def test_ambiguous(self):self.assertEqual(self.call(b'b'),-2)
    def test_right(self):self.assertEqual(self.call(b'c'),3)
    def test_missing(self):self.assertEqual(self.call(b'd'),-1)
    def test_back(self):self.assertEqual(self.call(b'a',10),0)
    def test_window(self):self.assertEqual(self.call(b'a',16),-1)
    def test_exact(self):self.assertEqual(self.call(b'b',13,1),1)
    def test_order(self):
        self.x.reverse()
        with self.assertRaises(ValueError):self.call(b'b')
    def test_short(self):
        with self.assertRaises(ValueError):self.call(b'b',14,0)

class Lag(unittest.TestCase):
    def setUp(self):
        self.t=np.array([0,6,10,14,28])
        self.u=np.array([0,1,1,2,0])[:,None]
        self.q=np.array([3,8,9,15,22,28])
        self.y=np.array([0,1,1,2,2,0])[:,None]
    def call(self):return lag_range(self.t,self.u,self.q,self.y)
    def test_bounds(self):self.assertEqual(self.call(),(0,0))
    def test_shift(self):
        self.q+=2
        self.assertEqual(self.call(),(0,2))
    def test_negative(self):
        self.q[-1]=26
        with self.assertRaises(ValueError):self.call()
    def test_value(self):
        self.y[2]=2
        with self.assertRaises(ValueError):self.call()
    def test_one(self):
        self.q[2]=8
        with self.assertRaises(ValueError):self.call()

class Bracket(unittest.TestCase):
    def setUp(self):self.t=np.array([11,22,33])
    def test_exact(self):self.assertEqual(bracket(self.t,22),(0,1))
    def test_between(self):self.assertEqual(bracket(self.t,23),(1,2))
    def test_left(self):self.assertIsNone(bracket(self.t,11))
    def test_right(self):self.assertIsNone(bracket(self.t,34))

class Samples(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,1,1,2,3,.3])
        self.x=np.column_stack([self.y,self.y])
    def calc(self,end=6):return fresh(self.x,self.y,1,end,.7)
    def test_hold(self):self.assertEqual(self.calc(),4)
    def test_short(self):self.assertIsNone(self.calc(4))
    def test_other(self):
        self.x[2,1]=1.1
        self.assertEqual(self.calc(),3)
    def test_dip(self):
        self.y[2]=.2
        self.assertIsNone(self.calc())
    def test_bad(self):
        with self.assertRaises(ValueError):self.calc(7)
    def test_return_to_value(self):
        self.x[4]=self.x[1]
        self.assertIsNone(self.calc())
