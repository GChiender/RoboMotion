from s2r_handoff.wheel_bound import lower
import numpy as np
import unittest
class Envelope(unittest.TestCase):
    def test_clipped(self):
        v=np.array([[.25,.5],[.5,.25],[0.,1.]])
        t=np.array([0.,1.,.75])
        np.testing.assert_array_equal(lower(v,t,.125),[.125,.375,0.])
