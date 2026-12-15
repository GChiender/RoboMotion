import unittest
import numpy as np
from s2r_refuge.wheel_envelope import envelope


class Bound(unittest.TestCase):
    def test_constant(self):
        np.testing.assert_allclose(envelope(np.full(17,3.),8.),[3]*7)
    def test_affine(self):
        np.testing.assert_allclose(envelope(np.arange(18)*.5,8.25),[8.25,7.75,7.75,7.75,7.75,.25,8.25])
    def test_kink(self):
        s=np.zeros(17);s[-3]=2
        np.testing.assert_allclose(envelope(s,8.),[0,0,.5,0,1,0,2])
    def test_cutoff(self):
        np.testing.assert_allclose(envelope(np.arange(18)+2.,0.),[2]*7)
    def test_outside(self):
        with self.assertRaises(ValueError):envelope(np.arange(4),1.75)
    def test_nan(self):
        with self.assertRaises(ValueError):envelope(np.array([0.,np.nan]),.25)
