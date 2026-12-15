import unittest
from s2r_reserve.single import rows

class Index(unittest.TestCase):
    def test_union(self):
        r=rows()
        self.assertEqual(len(r),224)
        self.assertEqual(len({v['grid_cm'] for v in r.values()}),224)
        self.assertEqual(len({v['family'] for v in r.values()}),99)
        self.assertEqual(r['F01']['family'],'纸品生产')
    def test_results(self):
        r=rows()
        new=[v for k,v in r.items() if k.startswith('N')]
        self.assertEqual(sum(v['gray_clean'] for v in new),12)
        self.assertEqual(sum(v['brake_clean'] for v in new),8)
        self.assertTrue(all(v['mask_clean'] is None for v in new))
