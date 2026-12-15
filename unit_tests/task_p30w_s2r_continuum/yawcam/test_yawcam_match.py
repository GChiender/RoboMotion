import unittest
import numpy as np
from s2r_continuum.yawcam_match import shift,mutual
class Compare(unittest.TestCase):
    def test_offset(self):
        a=np.array([30,40,50],dtype=np.uint8)
        b=np.array([15,25,35],dtype=np.uint8)
        np.testing.assert_array_equal(shift(a,b),a)
        np.testing.assert_array_equal(b,[15,25,35])
    def test_clip(self):
        np.testing.assert_array_equal(shift(np.array([0,0],np.uint8),np.array([1,255],np.uint8)),[0,127])
    def test_matching(self):
        self.assertEqual(mutual([(1,.2),(2,.3)],[(0,.4),(0,.6),(0,.2)]),[(0,1,.6)])
    def test_equal_limit(self):
        self.assertEqual(mutual([(0,.75)],[(0,.2)]),[])
        self.assertEqual(mutual([(0,.1)],[(0,.75)]),[])
    def test_bad(self):
        with self.assertRaises(ValueError):mutual([(1,.1)],[(0,.2)])
