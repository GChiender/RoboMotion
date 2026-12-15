import unittest
import numpy as np
from s2r_handoff import stand_critique as c

class TestTiming(unittest.TestCase):
    def test_impossible_midstep(self):
        data=np.array([.3,.7])
        self.assertTrue(c.matches(data,.5,20.5))
        self.assertFalse(c.matches(data,.5,20.25))
