import unittest
from s2r_contact.rgb_effect import stale
class Continuity(unittest.TestCase):
    def test_intervals(self):
        row=dict(ready_ns=1000,age_ns=250000003,conversion_ns=1,invalid=['age'])
        self.assertEqual(stale(row,1005),5)
        row.update(age_ns=249999997,invalid=[])
        self.assertEqual(stale(row,1005),3)
        self.assertEqual(stale(row,1001),0)
        with self.assertRaises(ValueError):stale(row,999)
    def test_invalid(self):
        self.assertEqual(stale(dict(ready_ns=10,invalid=['content']),29),19)
