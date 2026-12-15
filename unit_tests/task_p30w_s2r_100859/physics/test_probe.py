import unittest
import numpy as np
from probe import sustained

class TestProbe(unittest.TestCase):
    def test_sustained_uses_elapsed_duration_not_samples(self):
        t=np.array([-5, 5, 20, 30, 44, 46, 47, 60, 65])*1_000_000
        mask=np.array([1,0,1,0,1,1,1,1,0],bool)
        self.assertEqual(sustained(t,mask,20),.044)
        self.assertIsNone(sustained(t,mask,22))
