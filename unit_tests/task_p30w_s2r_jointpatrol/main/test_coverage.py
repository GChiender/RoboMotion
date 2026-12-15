import unittest
from s2r_jointpatrol import coverage
class Catalog(unittest.TestCase):
    def test_deterministic_no_success_filter(self):
        r=[('b','v','b','complete'),('a','v','a','geometry_outside_arrival')]
        self.assertEqual(coverage.representative(r),r[1])
        self.assertEqual(coverage.representative(r[::-1]),r[1])
    def test_duplicate_digest(self):
        with self.assertRaises(ValueError):coverage.representative([('a','v','a','complete'),('a','v','b','complete')])
    def test_missing(self):
        with self.assertRaises(ValueError):coverage.representative([])
