import unittest
from s2r_isolation.trace import compare_stage,phase,overlap_count
class Trace(unittest.TestCase):
    def test_classify(self):
        x=dict(rx_ns=10,deadline_ns=30,service_ns=10,wait_ns=5,submit_lag_ns=5,ready_ns=30,commit_ns=30,late=0)
        self.assertEqual(compare_stage(x),'ok')
        self.assertEqual(compare_stage(dict(x,deadline_ns=29,late=1)),'queue')
        self.assertEqual(compare_stage(dict(x,deadline_ns=24,late=1)),'submit')
        self.assertEqual(compare_stage(dict(x,deadline_ns=19,late=1)),'service')
        self.assertEqual(compare_stage(dict(x,commit_ns=35,late=1)),'publish')
        with self.assertRaises(ValueError):compare_stage(dict(x,ready_ns=32))
    def test_phase(self):
        self.assertEqual(phase(0,240000001),[0,11,12,13,14,15,16,17,18,19])
        self.assertEqual(phase(0,220000000),[])
    def test_working(self):
        self.assertEqual(overlap_count([(1,3),(2,5),(5,7)]),1)
        with self.assertRaises(ValueError):overlap_count([(1,0)])
