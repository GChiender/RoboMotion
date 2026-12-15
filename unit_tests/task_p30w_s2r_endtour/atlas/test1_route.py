import unittest
from math import dist
from s2r_endtour.atlas import Plan,near,barrier,insert,augment,route_length
class Paths(unittest.TestCase):
    def setUp(self):
        self.s=dict(size=[8.,7.],start=[1.,1.],points=[[7.,6.],[7.,1.],[1.,6.]],boxes=[])
    def test_triangle_optimum(self):
        p=Plan(self.s)
        choice=p.best()
        self.assertEqual(len(p.candidates),6)
        self.assertAlmostEqual(choice['distance'],22.)
        self.assertLess(choice['distance'],p.candidates[0]['distance'])
        self.assertEqual(choice['order'],(2,1,3))
    def test_path(self):
        p=Plan(self.s)
        self.assertEqual(p.path(1,0),list(reversed(p.path(0,1))))
        self.assertAlmostEqual(route_length(p.path(1,0)),dist(self.s['start'],self.s['points'][0]))
        self.assertGreaterEqual(near(self.s,p.path(1,0)),.8)
    def test_endpoints_insufficient(self):
        s=augment(self.s,[[3.,0.,3.3,3.,2.]])
        self.assertEqual(near(s,[[1.,1.],[7.,1.]]),0.)
        p=Plan(s)
        self.assertGreaterEqual(near(s,p.path(0,2)),.8-1.e-9)
        self.assertGreater(route_length(p.path(0,2)),6.)
    def test_isolation(self):
        for i in (1,2,3):
            s=augment(self.s,[barrier(self.s,i)])
            p=Plan(s)
            self.assertIsNone(p.path(0,i))
            self.assertIsNone(p.best())
        self.assertFalse(self.s['boxes'])
    def test_insert(self):
        p=Plan(self.s)
        line=p.path(2,1)
        box=insert(self.s,line)
        t=augment(self.s,[box])
        self.assertLess(near(t,line),.8)
        self.assertGreaterEqual(near(t,Plan(t).path(2,1)),.8-1.e-9)
    def test_invalid(self):
        for s in (dict(self.s,points=self.s['points'][:2]),dict(self.s,start=[7.,6.]),
                  dict(self.s,start=[0.,1.]),dict(self.s,start=[1.01,1.]),dict(self.s,size=[8.,float('inf')])):
            with self.assertRaises(ValueError):Plan(s)
