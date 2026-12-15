"""C1, nominal footprint vs axis-aligned boxes and boundary."""
import math
import unittest
from s2r_obstruction.clear import audit


def static(pose, *boxes):
    return audit({'size': [10,10], 'boxes': list(boxes)}, [], [pose], None)


class Footprint(unittest.TestCase):
    def test_left_wall_by_heading(self):
        for angle,extent in [(0,.497),(math.pi/2,.308),(math.pi/4,.805/math.sqrt(2))]:
            with self.subTest(angle=angle):
                r=static([1,4,angle])
                self.assertAlmostEqual(r['sampled_m'],1-extent)
                self.assertEqual(r['obstacle'],'wall:left')
                self.assertTrue(r['safe'])
                self.assertFalse(r['contact'])

    def test_box_corner_distance_is_euclidean(self):
        r=static([4,4,0], [4.797,4.708,6,6,.1])
        self.assertAlmostEqual(r['sampled_m'],.5)
        self.assertEqual(r['obstacle'],'fixed:0')

    def test_thin_crossing_contains_no_corner(self):
        r=static([4,4,math.pi/4], [3.99,2,4.01,6,1])
        self.assertLess(r['sampled_m'],0)
        self.assertTrue(r['contact'])

    def test_grazing(self):
        r=static([4,4,0],[4.497,4,5,5,1])
        self.assertAlmostEqual(r['sampled_m'],0)
        self.assertTrue(r['contact'])
        self.assertFalse(r['safe'])
