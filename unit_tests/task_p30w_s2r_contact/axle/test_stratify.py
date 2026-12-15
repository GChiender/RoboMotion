import numpy as np
import unittest
from s2r_contact import stratify as s


class Slices(unittest.TestCase):
    def test_separate_load(self):
        x=np.zeros((62,4),int)
        x[1:41,0]=-1;x[41:,0]=1
        self.assertEqual(s.slices(x),[(0,-1,3),(0,-1,19),(0,1,43)])
    def test_empty(self):
        self.assertEqual(s.slices(np.zeros((400,4),int)),[])
