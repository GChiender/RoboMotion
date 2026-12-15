import unittest
from s2r_interleave.congestion import breakdown
class Backlog(unittest.TestCase):
    def test_partition(self):
        ticks=[dict(seq=7,deadline_ns=130,commit_ns=140,rx_ns=25,service_ns=90,wait_ns=23,submit_lag_ns=2,late=1,ready_ns=140),
               dict(seq=8,deadline_ns=230,commit_ns=270,rx_ns=160,service_ns=106,wait_ns=0,submit_lag_ns=1,late=1,ready_ns=267)]
        a=breakdown(ticks)
        self.assertEqual([r['reason'] for r in a],['backlog','service'])
        with self.assertRaises(ValueError):breakdown([dict(ticks[0],ready_ns=150)])
