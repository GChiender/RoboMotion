import unittest
import numpy as np
from s2r_clock.edge_verify import channel_hits,epochs
from s2r_clock.edge import MS

class Counterexamples(unittest.TestCase):
    def test_sustained_one_spike(self):
        self.assertEqual(channel_hits(np.array([0,.5,0,.4,.4,.4]),.2),(3,None))
    def test_opposite_direction(self):
        self.assertEqual(channel_hits(np.array([-.2,-.2,-.2,.3,.3,.3]),.1),(3,0))
    def test_clock_reset(self):
        delta=np.arange(10,dtype=np.int64)*20*MS
        t=delta+1_500_000
        t[6:]-=1_000_000
        runs=epochs(t,0)
        self.assertEqual([(a,b) for a,b in runs],[(0,6),(6,10)])
