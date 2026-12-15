import unittest
from s2r_earlystop import fleet

class Fleet(unittest.TestCase):
    def test_triplet(self):
        rows=[dict(site='U808',kind='avoid_'+k,base_passed='1',long_passed=str(int(k!='clear')),
                   split_passed='1',split_reason='complete') for k in ('left','right','clear')]
        result=fleet.triplet(rows)
        self.assertEqual((result['base'],result['long'],result['split']),(3,2,3))
        self.assertEqual(result['deployment'],'REVIEW')
        for bad in (rows[:2],rows+[rows[0]],rows[:2]+[rows[0]],rows[:2]+[dict(rows[2],site='U809')]):
            with self.assertRaises(ValueError):fleet.triplet(bad)
    def test_reject_other_actions(self):
        with self.assertRaises(ValueError):fleet.standard('U802','outside')
