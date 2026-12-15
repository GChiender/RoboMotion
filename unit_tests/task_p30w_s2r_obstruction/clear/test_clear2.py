"""C2, contacts that endpoint-only evaluation misses."""
import math
import unittest
from s2r_obstruction.clear import audit


class Sweep(unittest.TestCase):
    def test_yaw_contact_between_rows(self):
        expected=.56-math.hypot(.497,.308)
        r=audit({'size':[6,6],'boxes':[]},[],[[.56,3,0],[.56,3,math.pi/2]],None)
        self.assertTrue(r['contact'])
        self.assertFalse(r['safe'])
        self.assertLessEqual(r['lower_m'],expected)
        self.assertGreaterEqual(r['sampled_m'],expected-1e-12)
        self.assertLessEqual(r['sampled_m']-r['lower_m'],.002000001)
        self.assertEqual(r['row'],0)

    def test_crossing_pillar(self):
        scene={'size':[6,6],'boxes':[[2.999,2.999,3.001,3.001,1]]}
        r=audit(scene,[],[[1,3,0],[5,3,0]],None)
        self.assertTrue(r['contact'])
        self.assertEqual(r['obstacle'],'fixed:0')

    def test_shortest_arc_at_pi(self):
        r=audit({'size':[6,6],'boxes':[]},[],[[.53,3,3.14],[.53,3,-3.14]],None)
        self.assertTrue(r['safe'])
        self.assertLess(r['substeps'],5)

    def test_positive_sample_but_unresolved_motion(self):
        r=audit({'size':[6,6],'boxes':[]},[],[[.4971,3,0],[.4971,3.003,0]],None)
        self.assertFalse(r['safe'])
        self.assertFalse(r['contact'])
