import unittest
import numpy as np
from s2r_traction.pulse import contrast,isolation


class Pulse(unittest.TestCase):
    def test_edges(self):
        t=np.array([100,120,151,181])*1000000
        self.assertEqual(isolation(t),[False,False,True,False])
    def test_alignment(self):
        u=np.array([[2.,-2.],[-3.,3.]])
        x=np.zeros((2,12,2));x[:,6,:]=u*.4
        self.assertTrue(np.allclose(contrast(u,x)[6],.4))
        with self.assertRaises(ValueError):contrast(u,x[1:])
