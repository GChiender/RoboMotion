import unittest
import numpy as np
from s2r_initial.autonomous_audit import residues,prefix

class Audit(unittest.TestCase):
    def test_circular(self):
        t=np.array([99,101,109,111])*1000000
        np.testing.assert_array_equal(residues(t,100000000),[-1,1,-1,1])
    def test_discontinuity(self):
        with self.assertRaises(AssertionError):prefix({'x':np.arange(4)},{'x':[0,1,3,2]})
