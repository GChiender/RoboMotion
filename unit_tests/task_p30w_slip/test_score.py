from pathlib import Path
import math
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Tools/p30_route_sim'))

class MetricGeometry(unittest.TestCase):
    def test_oriented_wall_signed_clearance(self):
        from slip_score import rectangle_clearance
        poses=np.array([[0.,0.,0.],[.5,0.,0.],[.55,0.,0.],[0.,0.,math.pi/2]])
        result=rectangle_clearance(poses,.5,.3,(1.,-.2,2.,.2))
        np.testing.assert_allclose(result,[.5,0.,-.05,.7],atol=1e-10)
        rotated=np.array([[0.,0.,math.pi/4]])
        got=rectangle_clearance(rotated,.5,.3,(1.,-3.,2.,3.))[0]
        self.assertAlmostEqual(got,1.-.8/math.sqrt(2.))
        diagonal=rectangle_clearance(poses[:1],.5,.3,(1.,1.,2.,2.))[0]
        self.assertAlmostEqual(diagonal,math.hypot(.5,.7))
    def test_stationary_travel_and_reverse_angle_wrap(self):
        from slip_score import interval_directions
        # Moving left along map X; body just beyond minus pi, fixed front optical axis.
        poses=np.array([[2.,0.,-math.pi+.1],[1.9,0.,-math.pi+.1],[1.9,0.,math.pi-.1]])
        headings,courses,valid=interval_directions(poses,np.array([0.,1.,2.]))
        self.assertTrue(valid[0]);self.assertFalse(valid[1])
        self.assertTrue(np.isnan(courses[1]))
        self.assertAlmostEqual(abs(courses[0]),math.pi)
        self.assertAlmostEqual(abs(headings[1]),math.pi)
    def test_entrance_corner_included(self):
        from slip_score import narrow_event
        import route_map
        w=route_map.NARROW_WALLS[0]
        x,y0,x1,face=w['bounds']
        poses=np.array([[x-.5,face+.30,0.],[x+.67,face+.4,0.]])
        info=narrow_event(poses,np.array([1.,2.]),w,.486,.30229)
        self.assertLess(info['cm'],2.)
        self.assertEqual(info['boundary'],'right')
        self.assertAlmostEqual(info['t_s'],1.)
