from s2r_rgb import inputs as r
import unittest
class Buffered(unittest.TestCase):
    def test_queue_in_ns(self):
        self.assertTrue(callable(r.queue))
        self.assertEqual(r.queue(20,41,0.0000035),45)
        self.assertEqual(r.queue(22,10,0.000004),26)
        for v in [0,-10,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):r.queue(20,41,v)
    def test_offset(self):
        self.assertTrue(callable(r.origin))
        # Only past board times AND evidence already received by host. No future minimum.
        a=[(95,199),(99,201),(101,158),(100,220)]
        self.assertEqual(r.origin(a,100,200,50),150)
        self.assertIsNone(r.origin(a,92,201,50))
        self.assertEqual(r.origin(a,100,205,50),155)
        self.assertEqual(r.origin(a,100,205,0),202)
        self.assertIsNone(r.origin(a,3_000_000_100,205,50))
    def test_bad_age(self):
        self.assertTrue(callable(r.judge))
        row=dict(gap_ms=0,pair=True,sync_ns=10_000_000,age_ns=250_000_000,ref=True,near=0,uncertain=0,
                 obstacle=False,alarm=False,retained=False)
        self.assertEqual(r.judge(row),'no_alarm')
        for k,v in [('pair',False),('ref',False),('sync_ns',10_000_001),('age_ns',250_000_001),
                    ('age_ns',-1),('age_ns',None),('gap_ms',251),('sync_ns',None)]:
            self.assertEqual(r.judge({**row,k:v}),'invalid')
        for k,v in [('retained',True),('alarm',True),('near',1),('uncertain',2),('obstacle',True)]:
            self.assertNotEqual(r.judge({**row,k:v}),'no_alarm')
    def test_missing_proof(self):
        self.assertTrue(callable(r.safe))
        self.assertFalse(r.safe('no_alarm',None))
        self.assertFalse(r.safe('near',True))
        self.assertFalse(r.safe('no_alarm',1))
        self.assertFalse(r.safe('invalid',True))
        self.assertTrue(r.safe('no_alarm',True))
