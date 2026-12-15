import unittest
from s2r_lighting.rating import matched
import numpy as np
class Prefix(unittest.TestCase):
    def pair(self,n):
        return {k:np.zeros((n,2)) for k in ['command','plant','mit','requested']}
    def test_first_distinct_tick(self):
        a,b=self.pair(6),self.pair(5)
        b['mit'][3,1]=1e-11;b['command'][4,0]=-1
        self.assertEqual(matched(a,b),dict(count=3,difference='mit'))
    def test_truncated(self):
        self.assertEqual(matched(self.pair(2),self.pair(3)),dict(count=2,difference='length'))
    def test_same(self):
        self.assertEqual(matched(self.pair(8),self.pair(8)),dict(count=8,difference=None))
    def test_bad_data(self):
        a=self.pair(3)
        a['requested'][2,1]=np.nan
        with self.assertRaises(ValueError):matched(a,self.pair(3))
