from copy import deepcopy
import math
from unittest import TestCase
from patrol30 import route
from s2r_detour.planning import exclusion,prepare
from s2r_vantage.layout import plan


class TestApproach(TestCase):
    lab=dict(size=[9,8],start=[1.,4.],points=[[7.,4.],[7.,2.],[7.,6.]],boxes=[])

    def test_tangent(self):
        p=plan(self.lab,1.,True)
        self.assertEqual(p['legs'][0][0][0],1.)
        self.assertAlmostEqual(abs(p['legs'][0][0][1]-4.),1.8)

    def test_fixed_band(self):
        scene=deepcopy(self.lab)
        expect=exclusion(scene)
        for tangent in (False,True):
            p=plan(scene,.8,tangent)
            self.assertEqual(p['cells'],expect)
            self.assertEqual(p['legs'][-1][-1],[.8,4.])
            old=[.8,4.]
            for goal,leg in zip(scene['points']+[old],p['legs'],strict=True):
                for point in leg:
                    self.assertTrue(route.clear(dict(scene,boxes=expect),old,point))
                    self.assertLessEqual(math.dist(old,point),2.600001)
                    old=point
                self.assertEqual(leg[-1],goal)
        self.assertEqual(scene,self.lab)

    def test_equal_and_blind(self):
        self.assertEqual(plan(self.lab,1.,False),prepare(self.lab))
        self.assertEqual(plan(self.lab,.8,True),plan(dict(self.lab,id='N415',anchor=[],side=1,distance=1.,start_ms=1),.8,True))

    def test_deny(self):
        narrow=dict(self.lab,points=[[6.,4.],[7.,4.],[6.,4.]],boxes=[[0,0,9,2.66,2],[0,5.34,9,8,2]])
        self.assertEqual(plan(narrow,.8,True)['status'],'REVIEW')
        for x in (.7,0.,1.2,float('nan'),True):
            with self.assertRaises(ValueError):plan(self.lab,x,True)
