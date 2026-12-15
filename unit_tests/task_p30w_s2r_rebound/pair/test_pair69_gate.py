from unittest import TestCase
from s2r_rebound import pair_gate as g
class Guard(TestCase):
    def test_common_bias_is_missed_by_agreement(self):
        self.assertFalse(g.check(2.,2.,0.))
    def test_wrap_and_threshold(self):
        self.assertTrue(g.check(-179.7,179.7,178.5))
        self.assertFalse(g.check(-179.699,179.7,178.5))
        self.assertFalse(g.check(1.50001,1.50001,0))
    def test_nonfinite(self):
        self.assertFalse(g.check(float('inf'),0,0))
    def test_single_packet_cannot_restore(self):
        gate=g.Guard('stamp')
        gate.step(0,(2,2),(-100,0))
        self.assertFalse(gate.open)
        for t in range(20,2110,20):
            gate.step(t,(0,0) if t%100==0 else None,(t-100,0) if t%100==0 else None)
        self.assertFalse(gate.open)
        for t in range(2120,2201,20):
            gate.step(t,(0,0) if t%100==0 else None,(t-100,0) if t%100==0 else None)
        self.assertTrue(gate.open)
    def warm(self):
        gate=g.Guard('stamp')
        for t in range(-2200,1,20):
            gate.step(t,(0,0) if t%100==0 else None,(t-100,0) if t%100==0 else None)
        self.assertTrue(gate.open)
        return gate
    def test_no_future(self):
        gate=self.warm()
        for t in range(20,101,20):
            gate.step(t,(2,2) if t==100 else None,(0,0) if t==100 else None)
        self.assertTrue(gate.open)
        for t in range(120,201,20):
            gate.step(t,(0,0) if t==200 else None,(100,0) if t==200 else None)
        self.assertFalse(gate.open)
    def test_time_limit(self):
        gate=self.warm()
        for t in range(20,101,20):gate.step(t,None,None)
        self.assertTrue(gate.open)
        gate.step(120,None,None)
        self.assertFalse(gate.open)
    def test_packet_from_future_or_stale(self):
        for t in (21,-100):
            gate=self.warm()
            gate.step(20,None,(t,0))
            self.assertFalse(gate.open)
            self.assertEqual(gate.reason,'invalid')
    def test_clock(self):
        gate=self.warm()
        with self.assertRaises(ValueError):gate.step(40,None,None)
    def test_disagreement(self):
        gate=self.warm()
        gate.step(20,(2,1),None)
        self.assertFalse(gate.open)
    def test_bad_camera(self):
        gate=self.warm()
        gate.step(20,(float('nan'),1),None)
        self.assertFalse(gate.open)
