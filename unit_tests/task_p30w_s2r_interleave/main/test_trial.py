import unittest
from s2r_interleave import trial as t

class Trial(unittest.TestCase):
    def test_early_expiry(self):
        meta=dict(fault='image_deadline',checks=[],restarts=[],issue=None,hit=None)
        self.assertTrue(t.rejected(meta))
        for k,v in [('issue','bad'),('restarts',[1]),('fault','unknown'),('hit',1),('checks',[1])]:
            self.assertFalse(t.rejected(dict(meta,**{k:v})))
    def test_event(self):
        self.assertEqual(t.expiration([(7,-4,0,12,140000000,0),(8,1,2,3,240000001,1)]),240)
        self.assertIsNone(t.expiration([(7,-4,0,12,140000000,0)]))
        self.assertEqual(t.expiration([(7,-4,0,12,140000001,0)]),140)
    def test_bad_order(self):
        for profile in [[(7,-1,0,2,3,0),(9,4,5,6,20000003,0)],[(7,-1,0,2,3,0),(8,4,5,6,8,0)]]:
            with self.assertRaises(ValueError):t.expiration(profile)
