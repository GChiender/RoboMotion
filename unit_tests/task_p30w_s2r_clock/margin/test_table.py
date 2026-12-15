import unittest
from s2r_clock import margin_table as t

class Report(unittest.TestCase):
    def test_distinct_denominators(self):
        r=[dict(valid='0',prior='1',current='0',both='0',unknown='0'),
           dict(valid='1',prior='1',current='1',both='0',unknown='0')]
        result=t.summarize(r)
        self.assertEqual(result['prior_fa'],1)
        self.assertEqual(result['current_fa'],0)
        self.assertEqual(result['both_fr'],1)
        self.assertEqual(result['unknown_fr'],1)
        self.assertEqual(result['valid'],1)
        self.assertEqual(result['invalid'],1)
    def test_no_upgrade(self):
        with self.assertRaises(ValueError):
            t.summarize([dict(valid='1',prior='0',current='1',both='0',unknown='0')])
