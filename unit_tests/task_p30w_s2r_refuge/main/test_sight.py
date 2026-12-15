import unittest
import numpy as np
from s2r_refuge import rays
class Range(unittest.TestCase):
    def test_box(self):
        box=[1.,1.,2.,3.,1.]
        self.assertEqual(rays.margin(np.array([[0.,0.],[3.,4.]]),[box]),0)
        self.assertAlmostEqual(rays.margin(np.array([[0.,0.],[0.,4.]]),[box]),1.)
        self.assertAlmostEqual(rays.margin(np.array([[0.,0.],[-1.,1.]]),[box]),2**.5)
    def test_camera(self):
        self.assertEqual(rays.origin((1.,2.,0.),1),(.7,2.))
        self.assertEqual(rays.origin((1.,2.,0.),0),(1.3,2.))
