import unittest
from s2r_continuum.interval import check
class WorkOrder(unittest.TestCase):
    def setUp(self):
        self.r={a+'_ns':str(n) for n,a in enumerate('resume native prepared copied released primary lane initial0 initial2 regions feature'.split())}
        self.r.update(parallel='1',affinity='8,10,12,14')
    def ok(self,**kw):return check(dict(self.r,**kw),1,'8,10,12,14')
    def test_works(self):self.assertTrue(self.ok())
    def test_release_at_copy(self):self.assertTrue(self.ok(released_ns=3))
    def test_too_early(self):self.assertFalse(self.ok(released_ns=2))
    def test_missed_secondary(self):self.assertFalse(self.ok(prepared_ns=0))
    def test_detection_after_copy(self):self.assertTrue(self.ok(native_ns=6,prepared_ns=7,released_ns=7))
    def test_not_ready(self):self.assertFalse(self.ok(released_ns=4,prepared_ns=7))
    def test_initial_before_copy(self):self.assertFalse(self.ok(primary_ns=0))
    def test_latent(self):self.assertFalse(self.ok(regions_ns=11))
    def test_cpus(self):self.assertFalse(self.ok(affinity='8,9,10,11'))
    def test_missing(self):self.assertFalse(self.ok(released_ns=''))
    def test_arm(self):self.assertFalse(self.ok(parallel=0))
    def test_baseline(self):self.assertFalse(check(dict(self.r,parallel='0'),0,'8,10,12,14'))
    def test_old(self):
        r=dict(self.r,parallel='0')
        for key in ('copied','prepared','regions','released'):r[key+'_ns']=''
        self.assertTrue(check(r,0,'8,10,12,14'))
