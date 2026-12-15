import unittest
from s2r_sweep.eyes import compare, match


class TestBudget(unittest.TestCase):
    def evaluate(self, delay=200, other=1400, valid=True, age=210, entry=1810):
        return compare(1000, 1080, 1580, entry, other, delay, age, valid)

    def test_replace_original_latency(self):
        self.assertEqual(self.evaluate(), (1200,110,110,True))

    def test_round_up_and_range_wins(self):
        self.assertEqual(self.evaluate(200.001,1180), (1220,90,130,True))

    def test_freshness_includes_control_tick(self):
        self.assertEqual(self.evaluate(201,None,True,231), (1220,90,90,True))
        self.assertEqual(self.evaluate(201,None,True,231.01), (1220,90,90,False))
        self.assertFalse(self.evaluate(valid=False)[3])

    def test_late_entry(self):
        self.assertEqual(self.evaluate(entry=1699.5)[1],-.5)

    def test_invalid(self):
        for args in [(-1,1080,1580,1810,None,201,209,True),
                     (1000,1080,980,1810,1280,201,209,True),
                     (1000,1080,1580,1810,1280,210,209,True)]:
            with self.assertRaises(ValueError): compare(*args)


class TestMatching(unittest.TestCase):
    def test_disjoint_duplicates(self):
        a=[0,0,100,100]
        b=[100,50,200,150]
        self.assertEqual(match([a,b],[a,a,b]),{0:0,1:2})

    def test_threshold(self):
        self.assertEqual(match([[0,0,10,10]],[[0,0,5,10]]),{0:0})
        self.assertEqual(match([[0,0,10,10]],[[0,0,4,10]]),{})
        self.assertEqual(match([],[]),{})

    def test_no_greedy_overcount(self):
        self.assertEqual(len(match([[0,0,10,10],[3,0,13,10]],[[1,0,11,10],[-2,0,8,10]])),2)


class TestEvidence(unittest.TestCase):
    def test_input_coverage(self):
        from s2r_sweep.eyes import records
        from collections import Counter
        rows = list(records())
        self.assertEqual(Counter(r['scope'] for r in rows), dict(empty=48,matched=264,no_entry=56,multiple_entries_unpaired=32))
        self.assertEqual(sum(r['scope']=='matched' and r['source_ms']<=int(r['deny_ms']) for r in rows),166)

    def test_source_identity_and_invalid_links(self):
        from s2r_sweep.eyes import collect, HISTORY,jsonl
        from pathlib import Path
        q=Path(__file__).resolve().parent/'正式'
        clocks=jsonl(HISTORY/'交付复核01/current_clocks.jsonl')
        source=jsonl(q/'复测/current.jsonl')
        rows=collect(q/'实速/async.jsonl',clocks,source)
        self.assertEqual(len(rows),1152)
        self.assertTrue(all('links' in r['full_issues'] for r in rows if r['sequence']==4481))
        source[0]['views'][1]['sequence'] += 1
        with self.assertRaises(ValueError): collect(q/'实速/async.jsonl',clocks,source)

    def test_profile_order(self):
        from s2r_sweep.eyes import panel
        with self.assertRaises(ValueError): panel([],[], 'replay')
