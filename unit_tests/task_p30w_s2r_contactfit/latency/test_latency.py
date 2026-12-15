import unittest
import numpy as np
from s2r_contactfit import latency as a

def seen(t,s='dq',sign=1.):
    return dict(status='estimated',interval_ms=t,channel=s,command_effort_change_nm_at_baseline=sign)
class Brackets(unittest.TestCase):
    def test_inclusive(self):
        self.assertEqual(a.pair(seen([5,7]),seen([3,5])),(2,0,4,True))
    def test_point_is_not_interval(self):
        self.assertFalse(a.pair(seen([5,7]),seen([2.99999,5]))[-1])
    def test_reversed(self):
        self.assertEqual(a.pair(seen([1,2]),seen([4,7])),(-5,-6,-2,False))
    def test_missing(self):
        self.assertIsNone(a.pair({'status':'no_response'},seen([1,3])))
    def test_sign(self):
        self.assertIsNone(a.pair(seen([1,4]),seen([1,3],sign=-1)))
    def test_channel(self):
        self.assertIsNone(a.pair(seen([1,4]),seen([1,3],'q')))
    def test_nan(self):
        with self.assertRaises(ValueError):a.pair(seen([1,np.nan]),seen([1,3]))
    def test_empty(self):
        with self.assertRaises(ValueError):a.pair(seen([1,4]),seen([3,2]))
class Intervention(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(5)+100
        self.y=np.arange(480).reshape(5,16,6)
    def test_axis(self):
        q=a.intervention(self.t,self.y,102,5)
        np.testing.assert_array_equal(q[:2],self.y[:2])
        np.testing.assert_array_equal(q[:,6:],self.y[:,6:])
        np.testing.assert_array_equal(q[:,:5],self.y[:,:5])
        np.testing.assert_array_equal(q[2:,5],np.tile(self.y[1,5],(3,1)))
        self.assertFalse(np.shares_memory(q,self.y))
    def test_all(self):
        q=a.intervention(self.t,self.y,102,None)
        np.testing.assert_array_equal(q[2:],np.repeat(self.y[1:2],3,axis=0))
    def test_order(self):
        with self.assertRaises(ValueError):a.intervention(self.t[::-1],self.y,102,5)
    def test_before(self):
        with self.assertRaises(ValueError):a.intervention(self.t,self.y,100,5)
    def test_unknown(self):
        with self.assertRaises(ValueError):a.intervention(self.t,self.y,102,16)
