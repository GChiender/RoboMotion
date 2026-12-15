import unittest
from s2r_coasting.vision_gpu import stamp


class TestStamp(unittest.TestCase):
    def test_visible_only(self):
        self.assertEqual(stamp(4473,0,100,30,True,True),(4473,0,70,1,1))
        self.assertEqual(stamp(4474,1,100,30,False,False),(4474,1,70,0,0))
        for v in [(4473,2,100,30,False,False),(4473,1,29,30,False,False),(4473,1,100,30,None,False)]:
            with self.assertRaises(ValueError):stamp(*v)

from s2r_coasting.vision import AlarmBook,period_windows
MS=1_000_000


class TestWarnings(unittest.TestCase):
    def test_retains_only_received(self):
        b=AlarmBook()
        self.assertEqual(b.status(10),(False,False,False))
        b.publish(11,10,True,False)
        self.assertEqual(b.status(11),(True,False,False))
        b.publish(15,20,False,True)
        self.assertEqual(b.status(20),(True,True,True))
        self.assertEqual(b.status(21),(True,True,False))

    def test_no_reversal(self):
        b=AlarmBook()
        b.status(20)
        with self.assertRaises(ValueError):b.publish(19,100,True,False)

    def test_negative_does_not_renew(self):
        b=AlarmBook()
        b.publish(10,20,True,False)
        b.publish(20,50,False,False)
        self.assertEqual(b.status(21),(True,False,False))

    def test_timing_bound(self):
        samples=period_windows([0,100*MS,200*MS],[80*MS,230*MS,300*MS])
        self.assertEqual(samples['gap_250'],1)
        self.assertEqual(samples['gap_230'],1)
        self.assertEqual(samples['worst_headroom_ms'],-20)

from s2r_coasting.vision import ceiling,coverage,old,tick_rows
from s2r_coasting.vision_loop import FAULTS,probe


class TestGate(unittest.TestCase):
    def test_upper_bound(self):
        result=ceiling(old.clocks())
        self.assertEqual((result['windows'],result['gap_250'],result['gap_230']),(575,12,263))
        self.assertGreater(result['minimum_ticks'],result['pairs'])
        self.assertFalse(result['230']['continuous_phases'])

    def test_one_pair_is_not_two(self):
        rows=[dict(done_ns=0,dispatch_ns=0,expiry_ns=80*MS,eligible=True)]
        metrics,flags=coverage(rows,0,60*MS,[])
        self.assertEqual(list(flags[::20]),[7,3,3])
        self.assertEqual(metrics['new_longest'],1)

    def test_no_future_alarm(self):
        frame=dict(ready_ns=70*MS,age_ns=130*MS,conversion_ns=0,alarm=True,people_risk=False,
                   early=[(40*MS,False,'video0')],seq=1,batch=0,strict_links=True,invalid=[])
        notes=[(t*MS,1,190*MS,True,False,'tap',0) for t in (40,70)]
        rows=tick_rows([frame],notes,[],[],0,120*MS)
        self.assertEqual([x['latched'] for x in rows],[0,0,1,1,1,1])
        self.assertEqual([x['warning'] for x in rows],[0,0,1,0,1,0])
        self.assertFalse(any(x['admit'] for x in rows))

    def test_drop_and_stale(self):
        data=[dict(done_ns=5*MS,dispatch_ns=0,expiry_ns=30*MS,eligible=True),
              dict(done_ns=None,dispatch_ns=24*MS,expiry_ns=55*MS,eligible=None)]
        _,flags=coverage(data,0,40*MS,[])
        self.assertEqual([int(flags[t]) for t in (4,5,11,23,24,31)],[0,7,1,1,0,0])

    def test_control_transitions(self):
        for case in FAULTS:
            result=probe(case,19)
            self.assertEqual(result['before'],1)
            self.assertEqual(result['permit_after_fault'],0)
            self.assertGreater(result['clean_retries'],0)
