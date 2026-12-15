import unittest
import numpy as np
from s2r_floorframe.clock_twin import overtaken

class Overtaken(unittest.TestCase):
    def setUp(self):
        self.t=np.array([1,2,3,4])
        self.a=np.array([10,14,21,25])
        self.b=np.array([8,9,15,18])
    def calc(self):return overtaken(self.t,self.a,self.b)
    def test_count(self):self.assertEqual(list(self.calc()[0]),[1,0,1,0])
    def test_strict(self):
        self.b[1]=10
        self.assertEqual(self.calc()[0][0],0)
    def test_lead(self):self.assertEqual(self.calc()[1].tolist(),[1,0,1,0])
    def test_reverse(self):
        self.a,self.b=self.b,self.a
        self.assertEqual(self.calc()[0].sum(),0)
    def test_order(self):
        self.b[2]=0
        with self.assertRaises(ValueError):self.calc()
    def test_bad(self):
        self.b=self.b[1:]
        with self.assertRaises(ValueError):self.calc()
