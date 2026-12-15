import unittest
import numpy as np
from s2r_hipphase.gait_math import modes
class Modal(unittest.TestCase):
    def test_common(self):np.testing.assert_allclose(modes([[1,1,1,1]]),[[1,0,0,0]])
    def test_diagonal(self):np.testing.assert_allclose(modes([[1,-1,-1,1]]),[[0,0,0,1]])
    def test_front(self):np.testing.assert_allclose(modes([[1,1,-1,-1]]),[[0,0,1,0]])
    def test_left(self):np.testing.assert_allclose(modes([[1,-1,1,-1]]),[[0,1,0,0]])
    def test_energy(self):
        x=np.random.default_rng(14).standard_normal((49,4))
        np.testing.assert_allclose((modes(x)**2).sum(axis=1),(x*x).mean(axis=1))
    def test_inverse(self):
        x=np.arange(52).reshape(-1,4)
        np.testing.assert_allclose(modes(modes(x))*4,x)
    def test_no_drop(self):
        with self.assertRaises(ValueError):modes(np.ones((4,3)))
    def test_nan(self):
        with self.assertRaises(ValueError):modes([[0,0,0,np.nan]])
