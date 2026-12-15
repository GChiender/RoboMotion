import unittest
from math import dist
from itertools import pairwise
from s2r_obstruction.source import load,partition,policy,MODES
class Plan(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len(load())*len(MODES),180)
    def test_partition(self):
        for _,_,plans in load().values():
            for plan in plans.values():
                if plan['result']:
                    for line in plan['result']['legs']:
                        for a,b in pairwise(line):
                            parts=partition(a,b)
                            self.assertEqual(parts[-1],b)
                            self.assertLessEqual(max(dist(x,y) for x,y in pairwise([a,*parts])),2.800001)
    def test_no_leak(self):
        self.assertEqual(policy('closed',True),'replan')
        self.assertEqual(policy('closed',False),'stop')
        self.assertEqual(policy('open',True),'stop')
        self.assertEqual(policy('open',False),'go')
    def test_unknown(self):
        for state in ('unknown',None,'stale'):
            self.assertEqual(policy(state,False),'stop')
            self.assertEqual(policy(state,True),'stop')
