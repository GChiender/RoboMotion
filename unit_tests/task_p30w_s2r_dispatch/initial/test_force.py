import unittest
import numpy as np
from s2r_dispatch.initial import support_load

class Force(unittest.TestCase):
    def test_momentum(self):
        np.testing.assert_allclose(support_load(50.,9.81,-1.,.03),[490.5,440.5,540.5])
    def test_flight(self):
        np.testing.assert_allclose(support_load(50.,9.81,-12.,-.03),[490.5,0.,0.])
