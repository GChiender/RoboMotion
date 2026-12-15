import unittest
import numpy as np
from s2r_scenecam.world import pose_at,marker
class Exposure(unittest.TestCase):
    def test_rear_delay(self):
        a=np.array([1,2,3,1,0,0,0.]);b=np.array([2,3,4,-1,0,0,0.])
        self.assertAlmostEqual(pose_at(a,b,1)[0],1.8)
        np.testing.assert_array_equal(pose_at(a,b,0),b)
        self.assertAlmostEqual(abs(pose_at(a,b,1)[3]),1.)
    def test_crossing(self):
        plan=dict(ms=40000,center=[4.,3.],lat=[0.,1.])
        self.assertIsNone(marker(plan,37999))
        self.assertIsNotNone(marker(plan,40000))
        self.assertEqual(tuple(marker(plan,40000)),(4.,3.))
        self.assertEqual(tuple(marker(plan,40500)),(4.,3.4))
        self.assertIsNone(marker(plan,42000))
