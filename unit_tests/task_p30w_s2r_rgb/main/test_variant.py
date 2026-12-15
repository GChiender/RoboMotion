import unittest
import numpy as np
from math import pi
from s2r_rgb import variant as v
class Correction(unittest.TestCase):
    def test_turn(self):
        self.assertTrue(callable(v.adjust))
        q=[.1,0,0,2**-.5,0,0,2**-.5]
        cmd=[0,0,-.65]
        x=v.adjust('center',q,[1,0],0,[0,0],cmd)
        self.assertLess(abs(x[0]),1e-8)
        self.assertGreater(x[1],0)
        self.assertTrue(-.65<x[2]<0)
        self.assertEqual(cmd,[0,0,-.65])
        self.assertEqual(v.adjust('center',q,[1,0],0,[.09,0],cmd),cmd)
        self.assertEqual(v.adjust('center',q,[1,0],0,[0,0],[0,0,0]),[0,0,0])
    def test_approach(self):
        self.assertTrue(callable(v.adjust))
        q=[0,0,0,1,0,0,0]
        cmd=[.15,.02,.1]
        a=v.adjust('slow',q,[.03,0],0,[0,0],cmd)
        self.assertTrue(.099<=a[0]<=.11)
        self.assertEqual(a[1:],cmd[1:])
        self.assertEqual(v.adjust('slow',q,[.3,0],0,[0,0],cmd),cmd)
        self.assertEqual(v.adjust('slow',q,[.01,0],0,[0,0],[0,0,0]),[0,0,0])
