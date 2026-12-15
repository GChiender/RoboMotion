import unittest
from s2r_settle.gate_proof import verify,example,local
class Proof(unittest.TestCase):
    def setUp(self):self.p=example('P01',200)
    def ok(self,r):return verify(r,'P01',200)
    def test_current(self):self.assertIs(self.ok(self.p),True)
    def test_missing(self):self.assertIsNone(self.ok(None))
    def test_stale(self):self.assertIsNone(self.ok(dict(self.p,ms=199)))
    def test_future(self):self.assertIsNone(self.ok(dict(self.p,ms=201)))
    def test_wrong_site(self):self.assertIsNone(self.ok(dict(self.p,site='P02')))
    def test_wrong_sensor(self):self.assertIsNone(self.ok(dict(self.p,source='RGB')))
    def test_wrong_clock(self):self.assertIsNone(self.ok(dict(self.p,clock='wall')))
    def test_wrong_robot(self):self.assertIsNone(self.ok(dict(self.p,robot='P30')))
    def test_occupied(self):self.assertIs(self.ok(dict(self.p,clear=False)),False)
    def test_nonboolean(self):self.assertIsNone(self.ok(dict(self.p,clear=1)))
    def test_stamp_type(self):self.assertIsNone(self.ok(dict(self.p,ms=200.0)))
    def test_invalid(self):self.assertIsNone(self.ok({}))
    def test_veto(self):
        x=local(None,'P01',200)
        self.assertFalse(x['visible'])
        self.assertNotIn('clearance_source',x)
