import unittest
import numpy as np
from s2r_unseen.cadence_math import schedule

class Cadence(unittest.TestCase):
    def test_rate(self):
        n=2001
        walk=np.ones(n,dtype=bool)
        for sign,rate in ((1,1-.05501671139366314/2),(-1,1+.025396849681415624/2)):
            cmd=np.tile([0,0,sign],(n,1))
            idx=np.flatnonzero(schedule(walk,cmd,1))
            self.assertLessEqual(abs((len(idx)-1)-1000*rate),1)
            self.assertTrue(all((np.diff(idx)>=1)&(np.diff(idx)<=3)))
            self.assertTrue(np.max(abs(idx - 2*np.arange(len(idx))/rate)) <= .52)

    def test_missing(self):
        for z in [np.nan,np.inf]:
            with self.assertRaises(ValueError):
                schedule(np.ones(3,dtype=bool),np.full((3,3),z),1.)
        with self.assertRaises(ValueError):
            schedule(np.ones(4,dtype=bool),np.ones((3,3)),1.)
        with self.assertRaises(ValueError):
            schedule(np.ones(4,dtype=bool),np.ones((4,3)),2.)

    def test_cut_and_boundary(self):
        w=np.ones(200,dtype=bool)
        cmd=np.tile([0.,0.,.95],(200,1))
        a=schedule(w,cmd,1.)
        cmd[:,2]=.94999
        baseline=np.arange(200)%2==0
        np.testing.assert_array_equal(schedule(w,cmd,1.),baseline)
        self.assertFalse(np.array_equal(a,baseline))
        cmd[:,2]=.95
        cmd[:,0]=.001
        np.testing.assert_array_equal(schedule(w,cmd,1.),baseline)
        cmd[:100,0]=0.
        w[100:105]=False
        b=schedule(w,cmd,1.)
        np.testing.assert_array_equal(a[:100],b[:100])
        self.assertTrue(b[100] and b[105])
        np.testing.assert_array_equal(b[105:],baseline[:95])

    def test_native_switch(self):
        rng=np.random.default_rng(3413)
        w=rng.random(500)>.2
        cmd=np.tile([0.,0.,-1.],(500,1))
        a=schedule(w,cmd,0.)
        self.assertTrue(a[0])
        for j in range(1,len(a)):
            self.assertEqual(a[j],not a[j-1] or w[j-1]!=w[j])
