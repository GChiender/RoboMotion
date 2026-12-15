import unittest
from s2r_horizon import drive
import numpy as np

class Timing(unittest.TestCase):
    def test_factorial(self):
        for mode,legs,wheel in [('legs',[10]*12,11),('wheels',[8]*4+[0]*8,10),
                                  ('full',[8]*4+[0]*8,11),('common',[10]*12,10),
                                  ('history',[8]*4+[0]*8,11),('common_history',[10]*12,10)]:
            self.assertEqual(drive.delays(mode).tolist(),legs+[wheel]*4,mode)
    def test_bad_mode(self):
        with self.assertRaises(ValueError):drive.delays('mix')
    def test_isolation(self):
        a=drive.delays('full')
        a[0]=100
        self.assertEqual(drive.delays('full')[0],8)
