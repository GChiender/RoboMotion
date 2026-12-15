import unittest
from s2r_endtour.clock_core import MS,FRESH
from s2r_endtour.clock_timing import timeline,budget

class Budget(unittest.TestCase):
    def sample(self,m):
        ts=[dict(seq=7+i,front_ns=i*70*MS,rear_ns=(i*70+7)*MS,dq_ns=(i*70+10)*MS,margin_ns=i,
                 rx_ns=(i*70+20)*MS) for i in range(2)]
        row=timeline(ts,[m,60*MS])[1]
        row.update(adjustment=3*MS,after_join=57*MS)
        return row

    def test_backpressure(self):
        t=self.sample(165*MS)
        parts=budget(t)
        self.assertEqual(parts['source_gap_ns'],70*MS)
        self.assertEqual(parts['dequeue_ns'],3*MS)
        self.assertEqual(parts['transfer_ns'],10*MS)
        self.assertEqual(parts['phase_loss_ns'],10*MS)
        self.assertGreater(t['publish_wait_ns'],0)
        self.assertEqual(parts['source_age_ns']+t['after_join']+t['publish_wait_ns']+parts['phase_loss_ns'],
                         FRESH-t['slack_ns'])

    def test_inconsistencies(self):
        row=self.sample(60*MS)
        for k in ['age_ns','slack_ns','after_join','deadline_ns','publish_wait_ns','tick_wait_ns','adjustment']:
            with self.subTest(k=k), self.assertRaises(ValueError):budget(dict(row,**{k:row[k]+1}))
