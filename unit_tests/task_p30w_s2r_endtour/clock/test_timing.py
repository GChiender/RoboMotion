import unittest
from s2r_endtour.clock_core import MS,STEP,FRESH
from s2r_endtour.clock_timing import elapsed,timeline

class Timing(unittest.TestCase):
    def test_equal(self):
        for delta in (-1,0,1):
            r=elapsed(10*MS,FRESH+10*MS+delta,-STEP)
            self.assertEqual((r['slack_ns'],r['late'],r['tick_wait_ns']),(-delta,int(delta>0),(-delta)%STEP))
            self.assertEqual(r['phases_late'],20-int(delta<=0))

    def test_phase(self):
        for p in range(20):
            start=p*MS-FRESH
            for d in [-STEP,-STEP+1,-1,0,1,STEP-1]:
                row=elapsed(start,p*MS+d,-STEP*2)
                failed={i for i in range(20) if (row['phase_mask']>>i)&1}
                expect={i for i in range(20) if min(x*STEP+i*MS for x in range(-2,4) if x*STEP+i*MS>=p*MS+d)>p*MS}
                self.assertEqual(failed,expect)
                self.assertEqual(row['late'],int(0 in expect))

    def test_backpressure(self):
        seq=[dict(seq=7+i,front_ns=i*MS-1,rear_ns=i*MS,dq_ns=i*MS+1,rx_ns=i*MS+2,margin_ns=3) for i in range(3)]
        events=timeline(seq,[200*MS-2,200*MS-2,201*MS-2])
        self.assertEqual([t['commit_ns'] for t in events],[200*MS,220*MS,240*MS])
        self.assertEqual([t['publish_wait_ns'] for t in events],[0,19*MS,37*MS])
        self.assertEqual(events[-1]['previous_ns'],MS-4)
        self.assertEqual(events[0]['previous_ns'],-104002188)

    def test_malformed(self):
        row=dict(seq=7,front_ns=-1,rear_ns=0,dq_ns=1,rx_ns=2,margin_ns=3)
        for f,m in [([],[]),([row],[]),([row],[0]),([row,row],[1,2]),([dict(row,dq_ns=2)],[1]),([row],[1.2])]:
            with self.assertRaises(ValueError):timeline(f,m)
