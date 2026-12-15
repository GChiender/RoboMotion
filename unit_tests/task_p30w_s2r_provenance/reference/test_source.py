import unittest
from s2r_provenance.reference import Source
M=1_000_000
class Timing(unittest.TestCase):
    def setUp(self):
        self.g=Source()
        self.assertIsNone(self.g.step(100*M,1,0,50*M,90*M,0))
    def test_replay(self):
        self.assertEqual(self.g.step(110*M,1,0,50*M,110*M,0),'duplicate_seq')
        self.assertEqual(self.g.tick(120*M),'duplicate_seq')
        self.assertEqual(self.g.step(200*M,2,100*M,150*M,190*M,0),'duplicate_seq')
    def test_missing(self):
        self.assertEqual(self.g.step(200*M,3,100*M,150*M,190*M,0),'seq_gap')
    def test_fresh_packet_old_measurement(self):
        self.assertEqual(self.g.step(180*M,2,0,150*M,175*M,0),'frozen_sample')
    def test_generated(self):
        self.assertEqual(self.g.step(110*M,2,20*M,50*M,100*M,0),'frozen_generation')
    def test_timeout(self):
        self.assertIsNone(self.g.tick(150*M))
        self.assertEqual(self.g.tick(150*M+1),'stale')
        self.assertEqual(Source().tick(0),'no_sample')
    def test_edge(self):
        self.assertIsNone(Source().step(146*M,3,0,50*M,100*M,4*M))
        self.assertEqual(Source().step(146*M+1,3,0,50*M,100*M,4*M),'stale')
        self.assertEqual(Source().step(100*M,1,0,50*M,100*M,4*M+1),'clock_uncertain')
    def test_clock(self):
        self.assertEqual(self.g.tick(0),'host_backwards')
        self.assertEqual(Source().step(60*M,1,0,58*M,60*M,3*M),'causality')
        self.assertEqual(Source().step(50*M,1,0,20*M,60*M,0),'causality')
    def test_numeric(self):
        for v in (None,True,1.1,float('nan')):
            self.assertEqual(Source().step(0,v,0,0,0,0),'bad_clock')
    def test_sim(self):
        g=Source()
        for i in range(100):
            t=(i*100-3180)*M
            self.assertIsNone(g.step(t,i,t-100*M,t-100*M,t,0))
            self.assertIsNone(g.tick(t))
    def test_receipt_gap(self):
        self.assertEqual(self.g.step(241*M,2,100*M,200*M,241*M,0),'receipt_gap')
