import unittest
from s2r_continuum.longqueue import check_state,SITES
class Queue(unittest.TestCase):
    def test_final(self):
        self.assertTrue(check_state(dict(state='COMPLETED',unfinished=[],pending=[]),[dict(site=s,complete=1,qualified=1,visits=3,fault_ms=None) for s in SITES]))
    def test_false_completion(self):
        self.assertFalse(check_state(dict(state='COMPLETED',unfinished=[],pending=[]),[dict(site='V702',complete=1,qualified=1,visits=3,fault_ms=None)]))
    def test_first_stops(self):
        row=dict(site='V702',complete=0,qualified=1,visits=1,fault_ms=1200)
        self.assertTrue(check_state(dict(state='REVIEW',unfinished=[2,3],pending=['V703']),[row]))
        self.assertFalse(check_state(dict(state='REVIEW',unfinished=[],pending=[]),[row]))

class IndependentSource(unittest.TestCase):
    def test_extended_order(self):
        from s2r_continuum.long_source import stream
        from s2r_continuum.auditclock import independent
        from s2r_isolation.score import timeline
        from s2r_continuum.runclock_external import FIELDS
        frames,dues,sides,ids=stream()
        rows=[dict(due_ns=d,seq=i,due_latency_ns=50000000+(k%103)*900000)
            for k,(d,i) in enumerate(zip(dues[8:],ids[8:],strict=True))]
        ticks=timeline(frames,[r['due_latency_ns'] for r in rows])
        self.assertEqual(independent(rows),[tuple(x[k] for k in FIELDS) for x in ticks])
        rows[-2]['due_ns']+=1
        with self.assertRaises((ValueError,AssertionError)):independent(rows)
