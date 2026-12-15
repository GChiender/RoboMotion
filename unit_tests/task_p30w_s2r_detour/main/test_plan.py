from unittest import TestCase
from copy import deepcopy
from s2r_detour.planning import diverted
from patrol30 import route


class Detour(TestCase):
    base=dict(size=[9,8],boxes=[],points=[[7.,4.],[7.,2.],[7.,6.]],start=[1.,4.])
    def test_avoids_both_ways(self):
        scene=deepcopy(self.base)
        prev=scene['start']
        for leg,goal in zip(diverted(scene),scene['points']+[prev],strict=True):
            self.assertEqual(leg[-1],goal)
            for point in leg:
                self.assertTrue(route.clear(dict(scene,boxes=[[2.,3.16,2.08,4.84,1]]),prev,point))
                prev=point
        self.assertEqual(scene,self.base)
    def test_no_route(self):
        scene=dict(self.base,boxes=[[0,0,9,2.66,2],[0,5.34,9,8,2]],points=[[6.,4.],[7.,4.],[6.,4.]])
        route.itinerary(scene)
        with self.assertRaises(ValueError):diverted(scene)
    def test_no_oracle(self):
        self.assertEqual(diverted(self.base),diverted(dict(self.base,side=1,at=90,anchor=[4.,4.])))
    def test_invalid(self):
        for x in [-1,0,8,9,10.5,True]:
            with self.assertRaises(ValueError):diverted(self.base,x)
