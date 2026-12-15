import unittest
from s2r_rebound.clock_sweep import review,blind,scan

class Sweep(unittest.TestCase):
    def test_earliest_visible(self):
        self.assertEqual('hold',review(False,(600,),50)['decision'])

    def test_does_not_observe_future_events(self):
        self.assertEqual(review(False,(),50),review(False,(601,602),50))

    def test_packet_deadline(self):
        self.assertEqual('go',review(False,(),100,uplink=200)['decision'])
        self.assertEqual('hold',review(False,(),100,uplink=201)['decision'])

    def test_counterexamples(self):
        self.assertEqual([0,19,19],[r['blocked_go'] for r in blind(19)])

    def test_301_closures(self):
        rows=scan((False,'flip',83))
        self.assertEqual([83,0,0],[r['blocked_go'] for r in rows])

    def test_301_openings(self):
        rows=scan((True,'flip',83))
        self.assertEqual([83,0,0],[r['stale'] for r in rows])
