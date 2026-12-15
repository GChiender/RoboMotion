import unittest
import numpy as np
from choose import runs

class Test(unittest.TestCase):
    def test_shorter_or_gap(self):
        t=np.arange(12,dtype=np.int64)*60000000
        self.assertFalse(runs(t[:10],t[:10],np.ones(10)))
        self.assertFalse(runs(t,t+np.r_[np.zeros(6),np.ones(6)*100000000],np.ones(12)))
        self.assertFalse(runs(t,t,-np.ones(12)))

    def test_first_y_only(self):
        t=np.arange(22,dtype=np.int64)*60000000
        y=np.r_[np.full(10,0.53), np.full(12,0.55)]
        self.assertEqual(runs(t,t,y),[(0,10),(10,21)])
