from unittest import TestCase
from s2r_vantage.replay import select,EXAMPLES


class Commands(TestCase):
    def test_allowlist(self):
        for sample in EXAMPLES:self.assertEqual(select(*sample)[2],'lookout')
        for sample in (('N410','both','avoid_clear'),('N411','old','avoid_clear'),
                       ('N411','turn','avoid_plus'),('../','turn','avoid_later6'),
                       ('N411','both','around_clear')):
            with self.assertRaises(ValueError):select(*sample)
