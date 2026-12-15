import unittest
import numpy as np
from s2r_dispatch import crouch_effect as e

class TestCrouchEffect(unittest.TestCase):
    def test_split(self):
        base=np.array([[0.,0.],[.3,0.]])
        centres=np.repeat(np.array([[[1.,0.]],[[1.05,0.]]]),4,axis=1)
        change=e.split(base,centres,0.)
        np.testing.assert_allclose(change,[300.,250.,50.])
        self.assertAlmostEqual(change[0],change[1]+change[2])
