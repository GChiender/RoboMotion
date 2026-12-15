import unittest
from s2r_recheck.rgb_live_gap import missing
class Missing(unittest.TestCase):
    def test_budget(self):
        prev=dict(ready_ns=1000000000,age_ns=175000000,conversion_ns=2000,invalid=[])
        self.assertEqual(missing(prev,1074998000),0)
        self.assertEqual(missing(prev,1074998001),1)
        self.assertEqual(missing(prev,1000000001),0)
        with self.assertRaises(ValueError):missing(dict(prev,invalid=['age']),1000000001)
