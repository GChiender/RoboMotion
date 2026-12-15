import unittest
import numpy as np
from s2r_hipphase.plant_math import sample,STEP
class BoardMatch(unittest.TestCase):
    def setUp(self):
        self.g=np.arange(240)*STEP
        self.t=np.array([0,STEP-1,STEP+1,3*STEP,7*STEP+2,80*STEP])
    def test_no_lookahead(self):
        i,k=sample(self.t,0,80*STEP,self.g)
        self.assertEqual(k.tolist(),[0,1,3,7])
    def test_no_seed_or_end(self):
        i,k=sample(self.t,0,80*STEP,self.g)
        self.assertEqual(i.tolist(),[1,2,3,4])
    def test_stale(self):
        with self.assertRaises(ValueError):sample(self.t,0,80*STEP,self.g[:3])
    def test_empty(self):
        with self.assertRaises(ValueError):sample(self.t,8*STEP,80*STEP,self.g)
    def test_duplicate(self):
        with self.assertRaises(ValueError):sample(self.t,0,80*STEP,np.repeat(self.g,2))
