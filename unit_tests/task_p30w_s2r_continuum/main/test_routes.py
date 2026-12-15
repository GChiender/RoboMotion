import unittest
import numpy as np
from s2r_continuum.routes import divergence

class TestRows(unittest.TestCase):
    def test_different(self):
        x=np.arange(30).reshape(10,3)
        y=x.copy()
        y[2:4,1]+=1
        self.assertEqual(divergence(x,y),(40,2,0))
    def test_shorter(self):
        x=np.zeros((12,16,6))
        self.assertEqual(divergence(x,x[:10]),(None,0,-40))
    def test_bad_axis(self):
        with self.assertRaises(ValueError):divergence(np.zeros((20,3)),np.zeros((20,4)))
