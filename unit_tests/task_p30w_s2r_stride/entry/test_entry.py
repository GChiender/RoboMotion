import unittest
import numpy as np
from s2r_stride.entry_math import timeline,partitions,period

class Clock(unittest.TestCase):
    def test_equal(self):
        t=np.array([10,1500010,4000010])
        q=np.array([2950010,2950011])
        np.testing.assert_array_equal(timeline(t,q,1450000),[0,1])

    def test_stale(self):
        t=np.array([10,1000010,2000010])
        for a,b,d in [(t,[t[-1]+53000000],0),(t,[5],0),(t,[4000],-1),(t[::-1],[200],0),(t,[100,90],0)]:
            with self.assertRaises(ValueError):timeline(a,np.array(b),d)

    def test_intervals(self):
        t=np.array([0,10000000,30000000,50000000])
        v=np.array([[0.,0,0],[1.,0,0],[1.,0,0],[0.,0,0]])
        q=t[1:]+[12,40,55]
        self.assertEqual(partitions(t,v,q),[(0,11),(12,54),(55,2000000)])

    def test_no_lookahead(self):
        t=np.array([100,200,300])
        a=np.array([101,201])
        self.assertEqual(timeline(t,a,0).tolist(),timeline(np.r_[t,400],a,0).tolist())

    def test_phase(self):
        q=np.arange(150)
        np.testing.assert_array_equal(q[period(q,1,61)],[1,61,121])
        with self.assertRaises(ValueError):period(q,1,1)
