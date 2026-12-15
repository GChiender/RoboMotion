import numpy as np
import unittest
from s2r_contactbias.score import equal,select
class Score(unittest.TestCase):
    def test_unequal(self):
        a=[dict(clip='a',x='1')]*5+[dict(clip='b',x='3')]
        self.assertAlmostEqual(equal(a,'x'),5**.5)
    def test_empty(self):
        with self.assertRaises(ValueError):equal([],'x')
    def test_nonfinite(self):
        with self.assertRaises(ValueError):equal([dict(clip='b',x='nan')],'x')
    def test_incomplete(self):
        with self.assertRaises(ValueError):select(dict(left=-1,right=0),{})
    def test_backslide(self):
        keys=('leg8','wheel','gyro','tilt')
        side=dict(left=-.02,right=-.01)
        rest={(c,k):.10 for c in ('pure','other','D') for k in keys}
        self.assertTrue(select(side,rest))
        self.assertFalse(select(dict(side,right=0),rest))
        self.assertFalse(select(side,{**rest,('D','gyro'):.10001}))
