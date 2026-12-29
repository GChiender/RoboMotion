import unittest
from review import ROOT,rows
from waypoint_grid import keys,validate,pair

class GridTests(unittest.TestCase):
    def test_cases_are_disjoint_and_cover_both_sides(self):
        blocks=[set(keys(s))for s in ('phases','distinct','unused')]
        self.assertEqual(list(map(len,blocks)),[6480,336,360])
        self.assertEqual(len(set.union(*blocks)),7176)
        self.assertEqual({r[2]for r in blocks[0]},{-1.3,1.3})
        self.assertTrue(all(k[0]=='waypoint'and k[-1]==150 for k in set.union(*blocks)))
        with self.assertRaises(KeyError):keys('unknown')
    def test_first_waypoint_and_trajectory_must_match(self):
        a=next(r for r in rows(ROOT/'balanced/same_all.csv')if r['style']=='waypoint' and r['mu']=='0.9' and r['r']=='-1.3'and r['g']=='2')
        b=rows(ROOT/'verified/sensed/overview.csv')[0]
        validate(a)
        self.assertEqual(pair(a,b)['g'],'2')
        for change in (dict(first_error='2.01'),dict(first_error='nan'),dict(style='fixed'),dict(zero_ticks='50'),dict(wheel='1')):
            with self.assertRaises(ValueError):validate({**a,**change})
        for change in (dict(pause='4'),dict(r='1.3'),dict(status='limit_or_stop'),dict(target='0')):
            with self.assertRaises(ValueError):pair(a,{**b,**change})
