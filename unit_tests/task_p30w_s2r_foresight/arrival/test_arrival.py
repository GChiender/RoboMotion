import unittest
from math import radians
from s2r_foresight.arrival_math import limits, drift


class TestArrival(unittest.TestCase):
    def test_inclusive(self):
        self.assertEqual(limits(.075, .005, 4.75, .25), (True, True))

    def test_j504_raw_would_pass(self):
        self.assertEqual(limits(.045, .004634, 4.659381, .353078), (True, False))

    def test_independent_position(self):
        self.assertEqual(limits(.079, .001001, 4., .25), (False, True))

    def test_nonfinite(self):
        for x in (float('nan'), -1., float('inf')):
            with self.assertRaises(ValueError):
                limits(.025, 0., 0., x)

    def test_wrap(self):
        self.assertAlmostEqual(drift(radians(179), radians(-179)), 2.)


class TestRecordedReview(unittest.TestCase):
    def test_review_matches_station_events(self):
        from s2r_foresight.arrival_run import audit
        for site, count, t, over in [('J504', 39, 268000, .012458765),
                                     ('J506', 34, 275600, .038051534)]:
            for group in ('单穿', '空场'):
                rows, checks, restarts = audit(group, site, {})
                self.assertEqual([r['task'] for r in rows], [10,11,15,16,24,25])
                self.assertEqual(rows[-1]['zero_ticks'], 90)
                self.assertEqual(rows[-1]['panel'], 'normal')
                self.assertEqual(rows[-1]['total'], count)
                self.assertEqual(rows[-2]['accepted'], 1)
                self.assertEqual(rows[-1]['accepted'], int(group == '空场'))
                if group == '单穿':
                    self.assertEqual((checks, restarts), (26,1))
                    self.assertEqual(rows[-1]['ms'], t)
                    self.assertAlmostEqual(rows[-1]['over_deg'], over, places=8)
                else:
                    self.assertEqual((checks, restarts), (count,0))
                    self.assertLess(rows[-1]['over_deg'], 0)
