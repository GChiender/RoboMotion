import unittest
import numpy as np
from s2r_transfer import stand

class Replay(unittest.TestCase):
    def test_order(self):
        self.assertTrue(callable(stand.envelope))
        with self.assertRaises(ValueError):stand.envelope([],np.zeros((0,16,8)),[],[],[])
    def test_effective(self):
        self.assertTrue(callable(stand.effective))
        stamps=np.array([100,120,140])
        samples=np.array([120,122,140,141])
        lag=np.array([0,1,20])
        np.testing.assert_array_equal(stand.effective(samples,stamps,lag),
             [[1,0,0],[1,1,0],[2,1,1],[2,2,1]])
        with self.assertRaises(ValueError):stand.effective(np.array([110]),stamps,lag)
        with self.assertRaises(ValueError):stand.effective(samples,stamps,np.array([-1]))
    def test_score(self):
        self.assertTrue(callable(stand.gate))
        row=dict(leg_rad=[.02]*12,wheel_rad_s=[.15]*4,gyro_rad_s=[.05]*3,gravity_rmse_deg=1.,
                 gravity_max_deg=3.)
        self.assertEqual(stand.gate(row),(16,True))
        self.assertEqual(stand.gate(dict(row,gravity_max_deg=3.1)),(16,False))
        self.assertEqual(stand.gate(dict(row,wheel_rad_s=[.15,.151,.15,.15])),(15,False))
        with self.assertRaises(ValueError):stand.gate(dict(row,leg_rad=[0.]*11))
