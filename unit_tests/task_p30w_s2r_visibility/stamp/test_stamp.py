import unittest
import numpy as np
from s2r_visibility.stamp import windows, curve, nomination, transfer, MS
class TestStamp(unittest.TestCase):
    def test_exclusive(self):
        self.assertEqual(windows(np.array([0,4,5,6,1706,3407])*MS,np.array([0,.5,.7,-.7,-.51,.8])), [(5*MS,1706*MS),(3407*MS,3407*MS)])
    def test_reversal(self):
        with self.assertRaises(ValueError):windows(np.array([2,2]),np.array([.5,.8]))
    def test_no_fast_turn(self):
        self.assertEqual(windows(np.arange(3),np.array([.4,.5,-.5])),[])
    def test_high_rate(self):
        with self.assertRaises(ValueError):windows(np.arange(3),np.array([.5,np.nan,.5]))
    def test_late(self):
        t=np.arange(1000)*MS
        left=np.arange(200,700,100)*MS
        for offset in (-100,11,120):
            # linear rate in deg/s
            expected=(left/MS+50+offset)*.1
            y=curve(t,np.arange(1000.),left,left+100*MS)
            self.assertEqual(nomination(y,expected)['best_ms'],offset)
    def test_uniform(self):
        self.assertIsNone(nomination(np.ones((301,8)),np.ones(8))['best_ms'])
    def test_wrong_sign(self):
        with self.assertRaises(ValueError):nomination(np.ones((301,8)),-np.ones(8),rescale=True)
    def test_boundary(self):
        with self.assertRaises(ValueError):curve(np.arange(400)*MS,np.arange(400.),np.array([149])*MS,np.array([249])*MS)
    def test_missing(self):
        with self.assertRaises(ValueError):curve(np.arange(100)*7*MS,np.arange(100.),np.array([200])*MS,np.array([300])*MS)
    def test_skipped(self):
        with self.assertRaises(ValueError):transfer(np.array([0,2]),np.array([10,110]),np.array([100,100]))
    def test_gap_measured(self):
        self.assertEqual(transfer(np.arange(3),np.array([10,110,213]),np.array([102,101,100])).tolist(),[2,-2])
