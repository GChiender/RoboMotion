import unittest
import numpy as np
from s2r_recovery import time_frames as f

class Timing(unittest.TestCase):
    def test_strict(self):
        t=np.array([10,20,30],np.int64)
        self.assertEqual(f.pick(t,30,0),1)
        self.assertEqual(f.pick(t,30,10),0)
    def test_interval(self):
        t=np.array([8,12,16,20],np.int64)
        self.assertEqual(f.interval(t,20,1),(4,8))
        self.assertEqual(f.interval(t[:3],20,2),(0,4))
        self.assertEqual(f.pick(t,20,4),1)
        self.assertEqual(f.pick(t,20,8),0)
    def test_invalid(self):
        for t in [np.array([9,9]),np.array([10,4]),np.array([1.,2.])]:
            with self.assertRaises(ValueError):f.pick(t,12,0)
        for a in [1,2]:
            with self.assertRaises(ValueError):f.pick(np.array([3,4]),a,0)
    def test_guard(self):
        self.assertEqual(f.common([(0,6),(3,9)]),(3,6))
        self.assertIsNone(f.common([(0,6),(6,9)]))
        self.assertIsNone(f.common([]))
    def test_identify(self):
        self.assertIsNone(f.unique([0.,0.,1.]))
        self.assertIsNone(f.unique([1.,1.,1.]))
        self.assertEqual(f.unique([1e-6,1.00001e-6,1.]),0)
        with self.assertRaises(ValueError):f.unique([float("nan")])
    def test_history_only(self):
        t=np.arange(800,dtype=np.int64)*10_000_000+1_500_000
        cmd=np.zeros((800,3)); cmd[30:500,2]=1.
        p=f.residual(t,t-1_500_000,cmd,t[524])
        self.assertGreater(p[0,2],0.)
        self.assertTrue((p[-1]==0).all())
        cmd[525:]=-1.
        np.testing.assert_array_equal(p,f.residual(t,t-1_500_000,cmd,t[524]))
    def test_dirty_prior(self):
        t=np.arange(800,dtype=np.int64)*10_000_000+1_500_000
        cmd=np.zeros((800,3));cmd[524,2]=1.
        with self.assertRaises(ValueError):f.residual(t,t-1_500_000,cmd,t[524])
    def test_guard_unavailable(self):
        t=np.arange(800,dtype=np.int64)*10_000_000
        with self.assertRaises(ValueError):f.residual(t,t,np.zeros((800,3)),t[15])
    def test_no_future(self):
        with self.assertRaises(ValueError):f.interval(np.array([10,20]),20,1)
    def test_history_choice(self):
        self.assertEqual(f.choose([1,7,3,4]),(0,1))
        self.assertEqual(f.choose([5,2,1,2]),(0,0))
        self.assertIsNone(f.choose([4,3,1,0]))
        self.assertIsNone(f.choose([5,5,2,1]))
        with self.assertRaises(ValueError):f.choose([1,8,0,1])
