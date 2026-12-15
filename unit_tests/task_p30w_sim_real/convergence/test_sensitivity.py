import unittest
import numpy as np
import sensitivity as ss

class Comparisons(unittest.TestCase):
    def test_cancellation(self):
        # Both endpoints match. Overshoot and subsequent recoil cancel.
        ms=1_000_000
        t=np.arange(0,1100,100,dtype=np.int64)*ms
        ref=np.zeros(len(t))
        alt=np.array([0,.25,.5,1.,1.2,.9,.6,.3,.1,0,0])
        out=ss.pair_yaw(t,ref,alt,400*ms,100*ms)
        self.assertAlmostEqual(out['terminal'],.1)
        self.assertAlmostEqual(out['zero_delta'],1.2)
        self.assertAlmostEqual(out['braking'],-1.1)
        self.assertEqual(out['first_gt_1_ms'],300.)
        self.assertAlmostEqual(out['yaw_rmse'],np.sqrt(np.mean(alt**2)))
        self.assertAlmostEqual(out['peak'],1.2)
        self.assertIsNone(ss.pair_yaw(t,ref,alt/2,400*ms,0)['first_gt_1_ms'])

    def test_window_invalid(self):
        t=np.arange(1000,dtype=np.int64)*1000000
        zero=np.zeros(len(t))
        self.assertRaises(ValueError,ss.pair_yaw,t,zero,zero,600000000,0)
        self.assertRaises(ValueError,ss.pair_yaw,t[::-1],zero,zero,100000000,0)
        self.assertRaises(ValueError,ss.pair_yaw,t,zero[:-1],zero,100000000,0)
        x=zero.copy()
        x[1]=np.nan
        self.assertRaises(ValueError,ss.pair_yaw,t,zero,x,100000000,0)

    def test_step_pairs(self):
        comparisons=ss.pairs()
        self.assertEqual(len(comparisons),24)
        self.assertEqual(len(set(comparisons)),24)
        self.assertIn(('refine','mid',125000,'mid',62500),comparisons)
        self.assertIn(('split','native',62500,'mid',62500),comparisons)
        self.assertIn(('latency','base',500000,'lag',500000),comparisons)
        self.assertNotIn(('latency','base',500000,'native',500000),comparisons)
