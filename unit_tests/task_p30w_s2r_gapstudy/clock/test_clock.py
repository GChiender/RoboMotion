import unittest
from s2r_gapstudy.clock import score


class TestClock(unittest.TestCase):
    def test_learned_period_keeps_cold_and_censored(self):
        # True events at 10 and 30; expected 50 ends past the last observable point.
        self.assertEqual(score([10, 30], [10, 30], 48, 20, 1),
                         [(None, 10, 'cold'), (30, 30, 'hit'), (50, None, 'cut')])

    def test_guard_boundary_and_lost_period(self):
        self.assertEqual(score([10, 29], [5, 10, 20, 29], 51, 20, 1),
                         [(None, 5, 'cold'), (None, 10, 'cold'), (None, 20, 'miss'),
                          (30, 29, 'hit'), (49, None, 'false')])
        self.assertEqual(score([10], [10], 31, 20, 1)[-1], (30, None, 'cut'))
        self.assertEqual(score([], [], 31, 20, 1), [])

    def test_miss_reanchors_without_backdating(self):
        self.assertEqual(score([10, 32, 53], [10, 32, 53], 60, 20, 1)[1:4],
                         [(30, None, 'false'), (None, 32, 'miss'), (52, 53, 'hit')])

    def test_bad_order(self):
        with self.assertRaises(ValueError):
            score([10], [10, 7], 60, 20, 1)

    def test_fit_excludes_other_spans_and_small_gaps(self):
        from s2r_gapstudy.clock import fit
        rows = [dict(channel='state',span=s,board_gap=ms*1_000_000,ordinal=x,
                     previous_board=x*100,previous_host=x*101) for s,x,ms in
                [('A1', 8, 15), ('C1', 9, 15), ('C1', 16, 7), ('C1', 29, 15)]]
        self.assertEqual(fit(rows,'state'), dict(ordinal=20,previous_board=2000,previous_host=2020))

    def test_payload_changes_despite_repeated_timestamps(self):
        from s2r_gapstudy.clock import duplicates
        self.assertEqual(duplicates([b'a', b'b', b'b', b'b', b'c']), 2)
        self.assertEqual(duplicates([b'a', b'b', b'a']), 0)

    def test_small_gap_cross_stream(self):
        from s2r_gapstudy.clock import overlap
        self.assertEqual(overlap((10,30),(20,50)),10)
        self.assertEqual(overlap((10,30),(30,50)),0)
        self.assertEqual(overlap((10,30),(50,60)),0)

    def test_d1_first_event_is_payload_repeat(self):
        from s2r_gapstudy.clock_raw import read,measure,source
        evt = next(r for r in read('事件') if r['span']=='D1' and r['channel']=='imu')
        span = next(r for r in read('各段') if r['span']=='D1' and r['lane']=='imu')
        root = source('D')[0][0][2].parent
        row = measure((root,evt,span,None))
        self.assertEqual((row['line'],row['first_repeat'],row['duplicate_dt_ns']), (9314,1,25083))
        self.assertIsNone(row['board_lead_ns'])

    def test_locked_periods(self):
        from s2r_gapstudy.clock_raw import read
        from s2r_gapstudy.clock_run import evaluate
        models, counts, _, _, _ = evaluate(read('事件'), read('各段'))
        self.assertEqual((models['imu']['ordinal'], models['target']['ordinal']), (29349,60348))
        self.assertEqual(sum(c['samples'] for c in counts if c['axis']=='ordinal' and not c['radius']),19996449)
        self.assertTrue(any(c['span']=='B1' and c['anchors']==c['gaps']==0 for c in counts))

    def test_warning_cannot_appear_after_observed_boundary(self):
        from s2r_gapstudy.clock import prewarning
        a = dict(ordinal=101,board=1000,host=100)
        p = dict(warning_at_ordinal=180,warning_board=1040,warning_host=140)
        n = dict(previous_board=1050,previous_host=150)
        self.assertEqual(prewarning(dict(ordinal=100),'imu',a,p,n),200)
        with self.assertRaises(ValueError):
            prewarning(dict(ordinal=100),'imu',a,dict(p,warning_host=151),n)
        with self.assertRaises(ValueError):
            prewarning(dict(ordinal=100),'imu',a,dict(p,warning_at_ordinal=181),n)
