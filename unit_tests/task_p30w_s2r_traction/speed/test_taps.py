import unittest
import numpy as np
from s2r_traction.speed_sim import weighted, package, phase


class Tap(unittest.TestCase):
    def test_velocity(self):
        v,n=weighted([(0,10.,[1.,2.,3.]),(0,30.,[3.,2.,1.]),(2,20.,[0.,0.,1.])])
        np.testing.assert_allclose(v[0],[2.5,2.,1.5])
        np.testing.assert_array_equal(n,[40,0,20,0])
        self.assertFalse(v[1].any())

    def test_trailing(self):
        a=np.zeros((51,3));a[20]=3.
        pos,avg=package(a,10)
        np.testing.assert_array_equal(pos,[10,20,30,40,50])
        self.assertEqual(avg[1,0],0.)
        self.assertAlmostEqual(avg[2,0],.3)

    def test_window(self):
        events=np.array([[0,11],[14,22]])*1000000000
        left,right=phase(np.arange(-1,24)*1000000000,events)
        self.assertEqual(sum(left),9)
        self.assertEqual(sum(right),6)
