import unittest
from s2r_reentry import fleet

class Fleet(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(site='U801',kind='avoid_'+k,passed='1',old_passed='1',reason='complete') for k in ('clear','left','right')]
    def test_fail_incomplete(self):
        for rows in [[],self.rows[:2],self.rows+[self.rows[0]],self.rows[:2]+[self.rows[0]]]:
            with self.assertRaises(ValueError):fleet.triplet(rows)
    def test_review_only(self):
        self.assertEqual(fleet.triplet(self.rows)['deployment'],'REVIEW')
        self.rows[1].update(passed='0',reason='drift_rotation')
        r=fleet.triplet(self.rows)
        self.assertEqual(r['passed'],2)
        self.assertEqual(r['flags'],{'left':'drift_rotation'})
    def test_invalid(self):
        self.rows[2]['site']='U802'
        with self.assertRaises(ValueError):fleet.triplet(self.rows)
