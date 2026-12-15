from unittest import TestCase
from s2r_linkbudget.phase import coverage

class Phase(TestCase):
    def test_grid(self):
        for tick in range(1,12):
            for ready in range(-6,23):
                for slack in (-1,0,1,2,tick-2,tick-1,tick,tick+1):
                    end=ready+slack
                    phases=coverage([(ready,end)],tick)
                    direct=[int(-(-(ready+k)//tick)*tick>end+k) for k in range(tick)]
                    got=[n for a,b,n in phases for k in range(a,b)]
                    self.assertEqual(got,direct)
    def test_joint(self):
        items=[(1,3),(2,6),(8,8),(3,4),(2,1)]
        rows=coverage(items,5)
        self.assertEqual([n for a,b,n in rows for k in range(a,b)],
             [sum(-(-(r+k)//5)*5>d+k for r,d in items) for k in range(5)])
    def test_invalid(self):
        for v,t in [([],10),([(1,2)],0),([(1,2)],1.5),([(1,2.2)],1)]:
            with self.assertRaises(ValueError):coverage(v,t)
