import unittest
import numpy as np
from s2r_impact.spacing import gap,travel
class TestFootprint(unittest.TestCase):
    def test_tangent(self):
        self.assertAlmostEqual(gap(.497+.14,0.),0.)
        self.assertAlmostEqual(gap(0.,-.308-.14),0.)
    def test_corner(self):
        self.assertAlmostEqual(gap(-.497-.03,.308+.04),-.09)
    def test_inside(self):
        self.assertAlmostEqual(gap(0.,0.),-.448)
    def test_vector(self):
        np.testing.assert_allclose(gap(np.array([0.,1.]),0.),[-.448,.363])
    def test_spin(self):
        q=np.array([[0,0,0,1,0,0,0],[0,0,0,2**-.5,0,0,2**-.5]])
        self.assertAlmostEqual(travel(q)[1],np.hypot(.994,.616)/2**.5)
    def test_move(self):
        q=np.array([[0,0,0,1,0,0,0],[.03,.04,0,1,0,0,0]])
        self.assertAlmostEqual(travel(q)[1],.05)
    def test_invalid(self):
        with self.assertRaises(ValueError):gap(np.inf,0)
