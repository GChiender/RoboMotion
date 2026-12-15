import unittest
from s2r_traction.catalog import confirm


class Catalog(unittest.TestCase):
    def test_mask(self):
        self.assertIsNone(confirm('weak_half',''))
        self.assertEqual(confirm('usable','0'),0.)
        with self.assertRaises(ValueError):confirm('weak_half','0')
        with self.assertRaises(ValueError):confirm('usable','')
        with self.assertRaises(ValueError):confirm('usable','nan')
