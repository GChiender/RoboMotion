import unittest
import numpy as np
from s2r_recheck import doubles as d

class TestDouble(unittest.TestCase):
    def test_seam(self):
        self.assertTrue(callable(getattr(d,'stitch',None)))
        x=np.arange(8)
        y=np.arange(5,12)
        n,z=d.stitch(x,y,(x,x*2),(y,y*2))
        self.assertEqual(n,3)
        np.testing.assert_array_equal(z[1],2*np.arange(12))
        with self.assertRaises(ValueError):d.stitch(x,y,(x,x*2),(y,y*2+1))
        with self.assertRaises(ValueError):d.stitch(x,y+3,(x,),(y+3,))
        with self.assertRaises(ValueError):d.stitch(x,y,(x,),(y,))
    def test_episodes(self):
        self.assertTrue(callable(getattr(d,'phases',None)))
        res=d.phases([3,4,5,7],2)
        self.assertEqual(res[0],('A2_rise',3,4))
        self.assertEqual(res[-1],('A2_release',7,300000007))
        with self.assertRaises(ValueError):d.phases([3,4,4,7],2)
