import unittest
import numpy as np
from s2r_jointloop.phase_chart import match

class Chart(unittest.TestCase):
    def test_alignment(self):
        np.testing.assert_array_equal(match(np.arange(7),np.array([1,2,3])),[1,2,3])
        with self.assertRaises(ValueError):match(np.arange(7),np.array([1.1,2,3]))
