import unittest
import numpy as np
from s2r_endtour import motion_route
class Range(unittest.TestCase):
    def test_span(self):
        f=np.arange(16.)
        self.assertTrue(motion_route.inside(f[::-1],0.))
        self.assertTrue(motion_route.inside(f,15.))
        self.assertFalse(motion_route.inside(f,15.01))
        self.assertFalse(motion_route.inside(f,-.01))
    def test_invalid(self):
        f=np.arange(16.)
        for invalid in [f[:1],np.full(16,np.nan),-f]:
            with self.assertRaises(ValueError):motion_route.inside(invalid,5.)
        with self.assertRaises(ValueError):motion_route.inside(f,np.inf)
