import unittest
from s2r_support.extension import ages,aligned
import numpy as np
class Extra(unittest.TestCase):
    def test_ages(self):
        t=1797070548480003265
        tx=np.arange(-240,0,2)*1000000+t-100000
        ti=np.arange(-240,0,5)*1000000+t-1400000
        self.assertEqual(ages(t,tx,ti,1450,1000),(3,6))
    def test_no_future(self):
        t=1797070548480003265
        x=np.arange(-240,10,2)*1000000+t-100000
        with self.assertRaises(ValueError):ages(t,x,x,1450,1000)
    def test_alignment(self):
        x=1797070548480003265
        a=aligned(x,2590,2611)
        self.assertEqual(a[0],x-2590_000_000)
        self.assertTrue(a[-1]+20000000>=x+52220_000_000)
        self.assertTrue((np.diff(a)==20000000).all())
        with self.assertRaises(ValueError):aligned(x,2591,2611)
