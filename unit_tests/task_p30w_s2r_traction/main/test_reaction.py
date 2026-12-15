import unittest
import numpy as np
from s2r_traction.reaction import torque,miss


class Reaction(unittest.TestCase):
    def test_moment_arm_and_direct(self):
        # Normal is Z. Tangent 1 is X. Wheel axis Y.
        frame=np.array([[0,0,1],[1,0,0],[0,1,0]])
        v=torque([0,1,0],[0,0,-.1],frame,[10,5,0,0,0,.2])
        self.assertAlmostEqual(v,-.3)
    def test_signed_miss(self):
        np.testing.assert_array_equal(miss(np.array([-2.,1.,3.]),-1.,2.),[-1,0,1])
        with self.assertRaises(ValueError):miss(np.array([1.]),1.,0.)
