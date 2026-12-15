import unittest
import numpy as np
from s2r_visibility.window import spans

class Clock(unittest.TestCase):
    def test_round(self):
        ready=np.array([0,250000000,450000000])
        due=np.array([260000000,450000000,550000000])
        self.assertEqual(list(spans(ready,due,0)),[True,False])
        self.assertEqual(list(spans(ready,due,10000000)),[True,True])
        self.assertEqual(list(spans(ready,due,1)),[False,False])
    def test_bad(self):
        with self.assertRaises(ValueError):
            spans(np.array([1,1]),np.array([5,6]),1)
