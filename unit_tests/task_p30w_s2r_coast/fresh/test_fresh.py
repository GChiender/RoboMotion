from unittest import TestCase
from s2r_coast.fresh import choose
M=1_000_000


class Selection(TestCase):
    def test_only_past(self):
        self.assertEqual(choose('latest',[(0,1,200*M),(1,5,250*M)],3), (0,[]))
        self.assertEqual(choose('latest',[(0,1,200*M),(1,5,250*M)],0), (None,[]))

    def test_latest(self):
        self.assertEqual(choose('latest',[(0,1,200*M),(1,5,250*M)],7), (1,[(0,'replaced')]))
        self.assertEqual(choose('fifo',[(0,1,200*M),(1,5,250*M)],7), (0,[]))

    def test_budget(self):
        self.assertEqual(choose('latest',[(0,1,200*M)],120*M), (0,[]))
        self.assertEqual(choose('latest',[(0,1,200*M)],120*M+1), (None,[(0,'budget')]))
        self.assertEqual(choose('latest',[(0,1,200*M)],201*M), (None,[(0,'expired')]))

from s2r_coast.fresh_gate import Gate

class Release(TestCase):
    @staticmethod
    def stream():
        g=Gate()
        for n in range(21):
            t=(n+1)*100*M
            g.observe(t,n,t-100*M,t+150*M,True,False)
        return g

    def test_needs_evidence(self):
        g=self.stream()
        self.assertEqual(g.sample(2100*M,False),(True,False))
        self.assertEqual(g.sample(2100*M,True),(True,False))
        self.assertEqual(g.sample(2250*M+1,True),(False,False))

    def test_disconnect(self):
        g=self.stream()
        for t in range(2100,4101,20):
            if t%100==0 and t>2100:
                g.observe(t*M,t//100-1,(t-100)*M,(t+150)*M,True,False)
            state=g.sample(t*M,True)
        self.assertEqual(state,(True,True))
        g.lose(4101*M)
        self.assertEqual(g.sample(4102*M,True),(False,False))
        g.up(4110*M)
        g.observe(4200*M,41,4100*M,4350*M,True,False)
        self.assertEqual(g.sample(4200*M,True),(False,False))

    def test_replay_and_late(self):
        g=self.stream()
        g.observe(2120*M,20,2010*M,2260*M,True,False)
        self.assertEqual(g.sample(2120*M,True),(False,False))
        with self.assertRaises(ValueError): g.sample(2119*M,True)

    def test_missing_tick_breaks_clear(self):
        g=self.stream()
        g.sample(2100*M,True)
        self.assertEqual(g.sample(2220*M,True),(True,False))
        self.assertEqual(g.clear_since,2220*M)

from s2r_coast.fresh_audit import ok,audit,clocks,simulate
from s2r_coast.fresh import jsonl
from s2r_coast.fresh_gate import challenge
from pathlib import Path
from copy import deepcopy


class Causal(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.anchors=clocks()
        cls.fifo=jsonl(Path(__file__).resolve().parent/'正式/耗时/fifo_clean.jsonl')

    def test_reference_timing(self):
        a=deepcopy(self.anchors[0])
        self.assertTrue(ok(a))
        self.assertFalse(ok(a[:1]))
        self.assertFalse(ok(self.anchors[8]))
        a[0]['refs']['state']['host_ns']=a[0]['host_ns']+1
        self.assertFalse(ok(a))

    def test_corruption(self):
        audit(self.fifo,self.anchors,'fifo','clean')
        a=deepcopy(self.fifo)
        a[0]['complete']=a[0]['dispatch']+1
        with self.assertRaises(ValueError):audit(a,self.anchors,'fifo','clean')

    def test_future_service_cannot_change_prefix(self):
        a=deepcopy(self.fifo)
        b=simulate(a,'latest','pause')
        a[200]['done']+=2_000*M
        c=simulate(a,'latest','pause')
        self.assertEqual(c[:200],b[:200])
        self.assertNotEqual(c,b)

    def test_link(self):
        rows=challenge()
        self.assertEqual(len(rows),300)
        self.assertTrue(all(q['precondition'] and not q['unsafe'] for q in rows))
        self.assertTrue(all(q['requalified_ms']-q['evidence_ms']>=2000 for q in rows))

    def test_clock_inversion(self):
        pair=deepcopy(self.anchors[0])
        pair[1]['raw_estimate_ns']=pair[1]['host_ns']+M
        self.assertFalse(ok(pair))

class TimeRegression(TestCase):
    def test_backwards_source(self):
        gate=Gate()
        self.assertTrue(gate.observe(100*M,0,80*M,310*M,True,False))
        self.assertFalse(gate.observe(101*M,1,70*M,300*M,True,False))
        self.assertFalse(gate.sample(102*M)[0])

    def test_unknown_alarm(self):
        gate=Gate()
        self.assertFalse(gate.observe(100*M,0,80*M,310*M,True,None))
        self.assertFalse(gate.sample(102*M)[0])
