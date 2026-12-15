import unittest
import numpy as np
from s2r_prefix import initial as s

class Seed(unittest.TestCase):
    def test_excludes_same_stamp(self):
        t=np.array([101,103,105],np.int64)
        self.assertEqual(s.before(t,103,2),0)

    def test_missing(self):
        for t in ([],[99],[100,102,102],[102,101],[103,104]):
            with self.assertRaises(ValueError):s.before(np.array(t,np.int64),103,2)
    def test_restrict(self):
        raw={'joint_names':s.NAMES}
        for name,gap,fields in s.STREAMS:
            raw[name]=np.array([50,100,150])
            for f in fields:raw[f]=np.array([[3.],[float('nan')],[8.]])
        p=s.prefix(raw,100)
        self.assertEqual(p['q'].tolist(),[[3.]])
        self.assertFalse(np.shares_memory(p['q'],raw['q']))
        with self.assertRaises(ValueError):s.prefix(raw,150)
        with self.assertRaises(ValueError):s.prefix(dict(raw,joint_names=s.NAMES[::-1]),100)

class Clock(unittest.TestCase):
    def test_counters_not_wall(self):
        from s2r_prefix.score import paired
        t=np.arange(17)*2000000+1000000
        t[7:]-=1010000
        ticks=np.array([3000000,13000000,23000000])
        np.testing.assert_array_equal(paired(t,ticks)[0],[1,6,11])
