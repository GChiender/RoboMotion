from test_event import feed,unittest,M
from s2r_frontier.eye_gate import Guarded


class Guard(unittest.TestCase):
    def test_handset(self):
        g=feed(Guarded())
        self.assertEqual(g.check(1000*M),('pad_missing',False))
        g.observe(1000*M,'pad',.04)
        self.assertEqual(g.check(1000*M),('pad_active',False))

    def test_wheel(self):
        g=feed(Guarded())
        g.observe(1000*M,'pad',0.)
        self.assertEqual(g.check(1000*M),('target_missing',False))
        g.observe(1000*M,'target',.001)
        self.assertEqual(g.check(1000*M),('target_active',False))
        g.observe(1000*M,'target',0.)
        self.assertEqual(g.check(1000*M),('state_missing',False))
        g.observe(1000*M,'state',-.151)
        self.assertEqual(g.check(1000*M),('state_active',False))
        g.observe(1000*M,'state',.15)
        self.assertEqual(g.check(1000*M),('quiet',True))

    def test_nonfinite(self):
        g=feed(Guarded())
        g.observe(1000*M,'pad',float('nan'))
        self.assertEqual(g.check(1000*M),('pad_active',False))

    def test_expiry(self):
        g=feed(Guarded())
        for key in ('pad','target','state'):g.observe(1000*M,key,0.)
        for ms in (1005,1010,1015,1020):g.sample(ms*M,ms*M,0.)
        self.assertEqual(g.check(1020*M),('quiet',True))
        self.assertEqual(g.check(1020*M+1),('target_missing',False))

    def test_unknown_key(self):
        g=Guarded()
        with self.assertRaises(ValueError):g.observe(1,'foo',0.)
