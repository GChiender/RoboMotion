from s2r_crossdepth import orders
import unittest
class Gate(unittest.TestCase):
    def test_forged_flag(self):
        self.assertFalse(orders.proof(dict(qualified_depth=1,inside50_ms=199.5)))
    def test_positive(self):
        p=dict(entry_raw_ms=1.,peak_depth_mm=50.,inside50_ms=200.,body_before_ms=500,cmd_before_ms=501,
               gap_mm=1.,body_overlap_raw_ms=0.,cmd_overlap_raw_ms=0.,qualified_depth=1,approved_old_rule=1)
        self.assertTrue(orders.proof(p))
        for k,v in [('entry_raw_ms',None),('peak_depth_mm',49.99),('inside50_ms',199.5),('body_before_ms',499.5),
                    ('cmd_before_ms',float('nan')),('gap_mm',0.),('cmd_overlap_raw_ms',.5),
                    ('qualified_depth',True),('approved_old_rule',0)]:
            self.assertFalse(orders.proof(dict(p,**{k:v})))
    def test_wrong_schedule(self):
        with self.assertRaises(ValueError):orders.queue(['V721','V721'])
