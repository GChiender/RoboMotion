import unittest
class Estimate(unittest.TestCase):
    def test_filter_first(self):
        from s2r_sameworld.forecast import plan
        v=plan()
        self.assertEqual(len(v),32)
        self.assertEqual(sum(x['control'] for x in v),4)
        self.assertEqual(min((x['forecast_ms'],x['site']) for x in v if x['eligible']),(812400,'V726'))
        self.assertFalse(next(x['eligible'] for x in v if x['site']=='V708'))
    def test_margin(self):
        from s2r_sameworld.forecast import estimate
        self.assertEqual(estimate(443400),890000)
        self.assertEqual(estimate(443600),890400)
        for x in [0,True,-1,443400.,443450]:
            with self.assertRaises(ValueError):estimate(x)
