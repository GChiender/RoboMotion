import unittest
import numpy as np
from s2r_mission.still_spatial import span,limit

class Footprint(unittest.TestCase):
    def test_S12_stripe(self):
        p=np.zeros((45,80),dtype=int)
        p[:,40:48]=1
        self.assertLess(span(p),.1)
        self.assertAlmostEqual(span(p),span(np.roll(p,30,axis=1)))
    def test_S13_wide(self):
        self.assertGreater(span(np.ones((45,80),dtype=int)),.8)
    def test_S14_sparse(self):
        p=np.zeros((45,80),dtype=int)
        p[10:15,7]=1
        self.assertIsNone(span(p))
    def test_S15_limit(self):
        self.assertAlmostEqual(limit([.2,.9,.8,None]),.18)
