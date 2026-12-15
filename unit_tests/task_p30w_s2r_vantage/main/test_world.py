import math
from unittest import TestCase
from s2r_vantage.field import flank
from s2r_impact.scene import cross
from patrol30 import route


class World(TestCase):
    def test_two_sides_fit_inside_floor(self):
        scene=dict(size=[9,8],start=[.8,4.],boxes=[])
        points=[]
        for n in [1,-1]:
            c=flank(scene,[[.8,5.8]],dict(kind='sudden',target=True,start=6000),n)
            line=[cross(c,True,t) for t in [6000,7439]]
            self.assertTrue(route.clear(scene,*line,.14))
            self.assertAlmostEqual(math.dist(*line),1.439)
            self.assertIsNone(cross(c,True,5999))
            points.append(line[0])
        self.assertAlmostEqual(math.dist(*points),1.44)

    def test_cannot_cross_wall(self):
        with self.assertRaises(ValueError):
            flank(dict(size=[9,8],start=[.8,4.],boxes=[[.3,5,2,6,1.]]),[[.8,5.8]],{},-1)
