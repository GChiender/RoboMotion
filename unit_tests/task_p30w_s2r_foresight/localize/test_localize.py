import unittest
import numpy as np
from s2r_foresight import localize as view

class Timing(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[1,0,100,194,2,1],[1,1,96,194,0,1],[2,0,200,291,2,1],[2,1,196,291,0,1]],float)

    def test_visible(self):
        self.assertEqual(view.latest(self.p,290),1)
        self.assertEqual(view.latest(self.p,291),2)

    def test_no_earlier(self):
        with self.assertRaises(ValueError):view.latest(self.p,193)

    def test_bad_latest(self):
        for field,bad in [(4,2),(5,0),(5,2),(3,190)]:
            r=self.p.copy();r[-1,field]=bad
            with self.assertRaises(ValueError):view.latest(r,301)

    def test_missing(self):
        for p in [self.p[[0,1,3]],self.p[[0,1,2,3,3]]]:
            with self.assertRaises(ValueError):view.latest(p,301)

class Similarity(unittest.TestCase):
    def test_brightness(self):
        a=np.arange(54*96*3).reshape(54,96,3)%110
        self.assertAlmostEqual(view.unit(a)@view.unit(a*2+10),1.)
    def test_texture(self):
        with self.assertRaises(ValueError):view.unit(np.zeros((54,96,3)))

class Geometry(unittest.TestCase):
    def test_orientation(self):
        q=view.pose(8.,(1.,2.,0.),(20,-20,90.,0,0,0))
        self.assertAlmostEqual(q[3:]@q[3:],1.)
        np.testing.assert_allclose(view.xyh(q),(1.02,1.98,np.pi/2),atol=1e-12)

    def test_alternate(self):
        pts={(0,0,0):.9,(20,0,1):.9,(40,0,0):.8,(0,0,-2):.75}
        self.assertEqual(view.choose(pts),((0,0,0),(40,0,0)))
