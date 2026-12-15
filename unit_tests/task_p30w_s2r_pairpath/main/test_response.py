import unittest
import numpy as np
from s2r_pairpath import response as m
class Response(unittest.TestCase):
    def test_ramp(self):
        a=np.array([[.04,0,-.08],[.02,0,-.04],[0,0,0],[0,0,0]])
        self.assertEqual(m.ramp(a,1),20)
        self.assertEqual(m.ramp(a,2),0)
        self.assertEqual(m.end([0,1,0,1,0,0]),80)
        with self.assertRaises(ValueError):m.end([0,1,1])
    def test_rearm(self):
        bad=np.array([[.02,.0,0.],[.0,.0,0.],[.1,.0,0.],[0,0,0]])
        with self.assertRaises(ValueError):m.ramp(bad,1)
    def test_expiry(self):
        self.assertIsNone(m.trip('rx20'))
        self.assertEqual(m.trip('rx20p14')[0],2776)
        self.assertEqual(m.trip('zeroDQ')[0],2767)

class PendingCheck(unittest.TestCase):
    def test_capture_without_ack(self):
        from s2r_pairpath.response import evaluate,HERE
        r,_,v=evaluate(HERE,'rx20p14','V706')
        self.assertEqual((len(v),r['pending_station'],r['qualified']),(2,3,0))
        self.assertGreater(r['fault_ms'],r['pending_ms'])
