import unittest
import numpy as np
from s2r_initial import state_eval as a


class Intervals(unittest.TestCase):
    def test_no_overlap(self):
        t=np.arange(1101,dtype=np.int64)*20_000_000
        y=a.ranges(t,100,np.array([0,10_000_000_000]),10_500_000_000)
        self.assertEqual(y['release'],(400,424))
        self.assertEqual(y['long'],(1,349))
        self.assertEqual(y['all'],(1,1000))
    def test_frozen(self):
        with self.assertRaises(ValueError):a.admission({'weight':1},'D2')
    def test_no_cherrypicking(self):
        v=a.variants(('z',0,1))
        self.assertTrue(all(k in v for k in ['free','bare','memory','tuned','vertical']))
