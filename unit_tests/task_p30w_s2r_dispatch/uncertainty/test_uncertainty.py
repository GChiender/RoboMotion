import unittest
import numpy as np
from s2r_dispatch.uncertainty import trailing,judge,angle,align

class Boundary(unittest.TestCase):
    def test_exact_window(self):
        self.assertTrue(np.isinf(trailing(np.zeros(25),26)[-1]))
        self.assertEqual(trailing(np.zeros(26),26)[-1],0.)
    def test_first_endpoint(self):
        a=np.r_[.011,np.zeros(25)]
        self.assertFalse(judge(np.array([0.,0.]),np.array([0.,0.]),trailing(a,26)[-2:],np.zeros(2)).any())
    def test_480(self):
        a=np.r_[.011,np.zeros(25)]
        self.assertEqual(trailing(a,25)[-1],0.)
    def test_inclusive(self):
        self.assertTrue(judge(.08,5.,.01,.05))
    def test_radial(self):
        self.assertFalse(judge(.080001,0.,0.,0.))
    def test_rotation(self):
        self.assertFalse(judge(.01,5.001,.01,.05))
    def test_spin(self):
        self.assertFalse(judge(.01,4.,.01,.05001))
    def test_wrap(self):
        self.assertAlmostEqual(angle(np.deg2rad(-179),np.deg2rad(178)),3.)
    def test_causality(self):
        np.testing.assert_array_equal(align([0,101,120],np.array([0,100,101,110,120])),[0,0,1,1,2])
    def test_no_padding(self):
        self.assertEqual(align([100],np.array([20]))[0],-1)
