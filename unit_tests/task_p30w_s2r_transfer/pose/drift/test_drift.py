import math
import unittest
import numpy as np

from s2r_transfer.pose_drift import Stream


class Drift(unittest.TestCase):
    def test_accumulation(self):
        q = np.array([1.,2.,.6,1.,0.,0.,0.])
        s = Stream(1,False)
        for sign in (-1,1):
            a = s.inject(q,0,sign)
            b = s.inject(q,13500,sign)
            self.assertAlmostEqual(b[0]-a[0],sign*.04)
            self.assertAlmostEqual(b[1]-a[1],sign*-.03)
            self.assertAlmostEqual(math.degrees(2*math.atan2(b[6],b[3])),sign*4.)

    def test_sparse(self):
        s = Stream(1,True)
        q = np.array([1.,2.,.6,1.,0.,0.,0.])
        self.assertIsNone(s.anchor(q,2999))
        a = s.anchor(q,3000)
        self.assertIsNotNone(a)
        self.assertAlmostEqual(np.linalg.norm(a[:2]-q[:2]),.01)
        self.assertLessEqual(abs(math.degrees(2*math.atan2(a[6],a[3]))),.35)
        self.assertIsNone(s.anchor(q,3001))

    def test_past_only(self):
        from s2r_transfer.pose_drift import estimator
        q = np.array([2.,2.,.6,1.,0.,0.,0.])
        correct = estimator({2:[2.01,2.,0.] })([2.,2.],q)
        self.assertEqual(correct(q)[0],2.)
        self.assertEqual(correct(q)[0],2.)
        self.assertAlmostEqual(correct(q)[0],2.01)
        nextq = q.copy()
        nextq[0] += .3
        self.assertAlmostEqual(correct(nextq)[0],2.31)

    def test_delayed_sample(self):
        q = np.array([2.,2.,.6,1.,0.,0.,0.])
        h = [q.copy() for _ in range(80)]
        h[-7][0]=8.
        self.assertAlmostEqual(Stream(2,False).observe(h,6,1)[0],8.04)
