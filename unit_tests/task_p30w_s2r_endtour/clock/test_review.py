import unittest
from copy import deepcopy
from s2r_endtour.clock_core import OLD,load,MS
from s2r_endtour.clock_review import structural,match,paired,phases,bands

class Review(unittest.TestCase):
    def test_metadata(self):
        a=load(OLD/'环境.json')['models'][0]
        b=deepcopy(a)
        b['main']['A1']+=0.25
        self.assertEqual(structural(a),structural(b))
        for k,v in [('fused',False),('before',0),('after',0)]:
            c=deepcopy(b)
            c['aux'][k]=v
            self.assertNotEqual(structural(c),structural(a))

    def test_all_fields(self):
        e=[dict(seq='7',k='',t='-10')]
        x=[dict(seq=7,k=None,t=-10,extra=1)]
        self.assertTrue(match(e,x))
        for bad in [[],[dict(x[0],k=0)],[dict(x[0],seq=8)],[dict(x[0],t=-11)]]:
            with self.assertRaises(ValueError):match(e,bad)

    def test_positive_pairs(self):
        def t(n,key,alarm,d):
            return dict(seq=n,measure_seq=key,latency_ns=d,alarm=alarm,alarm_join_ns=alarm,after_join=d)
        x=[t(7,112,None,8),t(8,113,5,12),t(9,114,2,4)]
        y=[t(7,112,8,20),t(8,113,None,10),t(9,114,1,3)]
        row=paired('xy',x,y)
        self.assertEqual([r['joint'] for r in row],[1,1,3,3])
        self.assertEqual([r['lost'] for r in row],[1,1,0,0])
        self.assertEqual(row[0]['median_delta_ns'],-1)
        with self.assertRaises(ValueError):paired('xx',x,y[::-1])

    def test_phase_coverage(self):
        row=dict(previous_ns=10*MS,commit_ns=260*MS,phase_mask=(1<<20)-2,late=0)
        stats=phases('a',[row])
        self.assertEqual(sum(t['late'] for t in stats),19)
        self.assertEqual(stats[0]['min_slack_ns'],0)
        with self.assertRaises(ValueError):phases('a',[dict(row,phase_mask=2)])

    def test_summary_percentiles(self):
        self.assertEqual(bands([2,4,6,8,10])['p95'],9.6)
        self.assertIsNone(bands([])['p99'])
