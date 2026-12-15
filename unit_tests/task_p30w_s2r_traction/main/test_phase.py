import unittest
import numpy as np
from s2r_traction.lag import increments


class TestLag(unittest.TestCase):
    def test_local(self):
        t=np.arange(201)
        x=np.array([t[:101],t[100:]+9])[:,:,None]
        step=increments(t,np.array([92,105]),x)
        np.testing.assert_array_equal(step,np.ones((2,12,1)))
    def test_reset(self):
        with self.assertRaises(ValueError):increments(np.arange(201),np.zeros(1),np.ones((2,101,1)))
        with self.assertRaises(ValueError):increments(np.arange(201),[101],np.ones((2,101,1)))
