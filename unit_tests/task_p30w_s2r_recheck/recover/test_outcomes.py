import unittest

from check_outcomes import held


class Lockout(unittest.TestCase):
    def setUp(self):
        self.e=dict(case='unconfirmed',pair_valid=True,
                    events=[dict(ms=305000,status='REVIEW',stop=True,index=8,
                                 reference_ok=True,route_ok=True)])
    def test_review(self):
        self.assertTrue(held(self.e))
    def test_early(self):
        self.e['events'][-1]['ms']=301200
        self.assertFalse(held(self.e))
    def test_wrong_reason(self):
        self.e['case']='blocked'
        self.assertFalse(held(self.e))
    def test_skipped(self):
        self.e['events'][-1]['index']=9
        self.assertFalse(held(self.e))
