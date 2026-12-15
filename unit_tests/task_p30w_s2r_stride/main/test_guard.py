import unittest
import numpy as np
from s2r_stride import guard
class Guard(unittest.TestCase):
    def test_switch(self):
        tx=10**18+np.arange(5)*10_000_000
        on=np.array([0,0,1,1,0])
        np.testing.assert_array_equal(guard.edges(tx,on),tx[[2,4]])
        for flag in [np.ones(5),np.array([0,1]),[0,0,0,0,2]]:
            with self.assertRaises(ValueError):guard.edges(tx,np.array(flag))
    def test_rms(self):
        self.assertAlmostEqual(guard.combined([1,3],[0,2]),3**.5)
        with self.assertRaises(ValueError):guard.combined([0],[1])
