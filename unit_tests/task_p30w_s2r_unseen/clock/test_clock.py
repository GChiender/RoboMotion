import unittest
import numpy as np
from s2r_unseen import clock_math as c

class TestClock(unittest.TestCase):
    def test_delay(self):
        mt=np.arange(0,13,2)*c.MS
        idx=c.plan(np.array([4,5,6])*c.MS,mt)
        np.testing.assert_array_equal(idx[:,:4],np.repeat([[0],[0],[1]],4,axis=1))
        np.testing.assert_array_equal(idx[:,4:],np.repeat([[2],[2],[3]],12,axis=1))
    def test_stale(self):
        for stamps in [[6,7],[0,1],[0,0,6],[1,5,3]]:
            with self.assertRaises(ValueError):
                c.plan(np.array([9])*c.MS,np.array(stamps)*c.MS)
    def test_future(self):
        np.testing.assert_array_equal(c.plan(np.array([6])*c.MS,np.array([2,5,7])*c.MS),
                                      c.plan(np.array([6])*c.MS,np.array([2,5,8])*c.MS))
    def test_groups(self):
        a=np.zeros((16,6))
        b=np.ones_like(a)
        legs=c.inject('legs',a,b)
        np.testing.assert_array_equal(legs[:12],b[:12])
        np.testing.assert_array_equal(legs[12:],a[12:])
        np.testing.assert_array_equal(a+b,c.inject('all',a,b))
        np.testing.assert_array_equal(legs+c.inject('wheels',a,b),b)
        self.assertFalse(a.any())
    def test_decompose(self):
        a=np.zeros((16,6))
        b=np.ones_like(a)
        b[12:,1]=[3,-2,-2,3]
        d=c.inject('diag',a,b)
        r=c.inject('rest',a,b)
        np.testing.assert_array_equal(d[12:,1],[2.5,-2.5,-2.5,2.5])
        np.testing.assert_array_equal(r[12:,1],np.full(4,.5))
        self.assertEqual(np.count_nonzero(d+r),4)
