import unittest
import numpy as np
from s2r_gapstudy.motion import projection


class Projection(unittest.TestCase):
    def test_latest_skips_backlog_including_exact_tie(self):
        t=1_797_070_545_466_614_973+np.arange(12)*2_000_000
        a=t[0]+np.array([0,16_000_000,16_100_000,18_100_000])
        self.assertEqual(list(projection(t,a,'latest')),[0,8,8,9])

    def setUp(self):
        self.t=np.arange(20)*2_000_000
        self.a=np.array([0,16_900_000,17_000_000,18_900_000])

    def test_queued_follows_publication_order(self):
        self.assertEqual(list(projection(self.t,self.a,'queue')),[0,1,2,3])

    def test_queue_future(self):
        with self.assertRaises(ValueError):
            projection(self.t,np.array([0,1_000_000,3_000_000]),'queue')

    def test_never_cross_original_gap(self):
        self.t[3:]+=2_000_001
        with self.assertRaises(ValueError):
            projection(self.t,self.a,'latest')

    def test_timestamp_types(self):
        with self.assertRaises(ValueError):
            projection(self.t.astype(float),self.a,'latest')

    def test_gap_incomplete(self):
        with self.assertRaises(ValueError):
            projection(self.t[:10],self.a,'latest')

    def test_unknown(self):
        with self.assertRaises(ValueError):
            projection(self.t,self.a,'hold')

    def test_same_anchor(self):
        with self.assertRaises(ValueError):
            projection(self.t,self.a+1,'latest')

    def test_nonmonotone(self):
        with self.assertRaises(ValueError):
            projection(self.t,self.a[[0,2,1,3]],'latest')

    def test_random_exact_integer_ns(self):
        rng=np.random.default_rng(18)
        for _ in range(16):
            t=1_797_070_545_466_614_973+np.cumsum(rng.integers(1950000,2050000,42))
            a=t[0]+np.r_[0,rng.integers(15500000,18300000)+np.arange(21)*2_000_000]
            expected=[max(i for i,k in enumerate(t) if k<=s) for s in a]
            self.assertEqual(list(projection(t,a,'latest')),expected)

    def test_case_wrap(self):
        from s2r_gapstudy.motion import relative
        xyzw=lambda q:np.array([[0,0,np.sin(np.deg2rad(v)/2),np.cos(np.deg2rad(v)/2)] for v in q])
        a,b=relative(xyzw([179,-179,-170]),xyzw([-175,-174,-165]))
        np.testing.assert_allclose(a,[0,2,11],atol=1e-9)
        np.testing.assert_allclose(b,[0,1,10],atol=1e-9)
