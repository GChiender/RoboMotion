import unittest
from s2r_interleave import clock as c
class Budget(unittest.TestCase):
    def test_edge(self):
        self.assertEqual(c.judge(0,240_000_000),(240_000_000,False))
        self.assertEqual(c.judge(0,240_000_001),(240_000_000,True))
    def test_negative(self):
        self.assertEqual(c.judge(-104_002_188,140_000_000),(140_000_000,False))
        self.assertEqual(c.judge(-104_002_188,140_000_001),(140_000_000,True))
    def test_bad_types(self):
        for x in (1.0,True,None):
            with self.assertRaises(ValueError):c.judge(x,20)
    def test_phase(self):
        self.assertEqual(c.judge(0,250_000_000,10_000_000),(250_000_000,False))
        for phase in (-1,20_000_000):
            with self.assertRaises(ValueError):c.judge(0,10,phase)
    def test_order(self):
        ticks=list(c.project([(7,-2,0,1,3,10,0,1,2),(8,3,4,5,4,11,0,2,3)],[80_000_000,2]))
        self.assertEqual([z['commit_ns'] for z in ticks],[80000010,100000010])
        self.assertEqual(ticks[1]['previous_ns'],-5)
    def test_invalid_source(self):
        src=[(7,-2,0,1,3,10,0,1,2)]
        for bad in [[],[-1],[0],[1.0]]:
            with self.assertRaises(ValueError):list(c.project(src,bad))
    def test_measured(self):
        table=[dict(seq='4473',due_ns='0',submit_ns='1',begin_ns='2',finish_ns='7',latency_ns='7')]
        self.assertEqual(c.latencies(table,[90]),[7])
        for key,bad in [('due_ns','1'),('seq','1'),('submit_ns','-1'),('finish_ns','1')]:
            with self.assertRaises(ValueError):c.latencies([{**table[0],key:bad}],[90])
        with self.assertRaises(ValueError):c.latencies(table,[90,91])
