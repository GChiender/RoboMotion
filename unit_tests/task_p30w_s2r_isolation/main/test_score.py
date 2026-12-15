import unittest
from s2r_isolation.score import timeline, ordered

class Source(unittest.TestCase):
    def test_previous_stamp(self):
        # seq, front, rear, dequeue, uncertainty, arrival
        f=[[7,-6,0,1,2,10],[8,1,2,3,1,12]]
        with self.assertRaises(ValueError):timeline(f,[2])
        f[0][1]=-5_255_000
        d=timeline(f,[139_999_990,19_999_988])
        self.assertEqual([v['commit_ns'] for v in d],[140000000,160000000])
        self.assertEqual(d[1]['previous_ns'],-5255002)
        self.assertEqual(d[0]['late'],0)
        self.assertEqual(timeline(f,[139_999_991,19_999_988])[0]['late'],1)
    def test_subwindow(self):
        f=[[7,-5255000,0,1,2,10],[8,1,2,3,1,12]]
        self.assertEqual(timeline(f,[10],start=1)[0]['previous_ns'],-5255002)
    def test_clock_integrity(self):
        keys='due submit begin decoded primary lane initial0 initial2 native feature post finish'.split()
        x={k+'_ns':i for i,k in enumerate(keys)}
        x.update(service_ns=9,wait_ns=1,due_latency_ns=11,latency_ns=10)
        self.assertTrue(ordered(x))
        for k in ['service_ns','wait_ns','begin_ns','lane_ns','native_ns','due_latency_ns','latency_ns']:
            self.assertFalse(ordered(dict(x,**{k:77})))
