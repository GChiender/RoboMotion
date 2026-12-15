import unittest
import numpy as np
from s2r_traction.pair import receipt,matched


class Pair(unittest.TestCase):
    def test_times(self):
        a=np.arange(200)
        self.assertEqual(matched(a,a.copy()),200)
        with self.assertRaises(ValueError):matched(a,a+1)
    def test_late(self):
        a=np.zeros((25,45))
        a[:,3]=1.
        self.assertTrue(receipt(a,[0,0],0)['pass_window'])
        for col,v in ((0,.0801),(7,.011),(12,.051),(6,.05)):
            x=a.copy();x[2,col]=v
            self.assertFalse(receipt(x,[0,0],0)['pass_window'])
        with self.assertRaises(ValueError):receipt(a[1:],[0,0],0)
