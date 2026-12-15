import numpy as np
import unittest
from verify_new import normalized


class TestNorm(unittest.TestCase):
    def test_centered(self):
        q=np.array([[1.,4.],[3.,6.]])
        a=normalized(q,q+1)
        self.assertAlmostEqual(a['centered_rms'],1.)
        self.assertAlmostEqual(a['relative'],1/np.sqrt(15.5))
    def test_cannot_normalize(self):
        self.assertRaises(ValueError,normalized,np.ones((5,2)),np.zeros((5,2)))
