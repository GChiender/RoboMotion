from unittest import TestCase
import numpy as np
from s2r_rate.ray import rays_after

F=np.array([[0.,-1,0],[0,0,-1],[1,0,0]])
R=np.array([[0.,1,0],[0,0,-1],[-1,0,0]])
I=np.eye(3)
LEFT=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
class Rays(TestCase):
    def test_both(self):
        for cam in (F,R):
            np.testing.assert_array_equal(rays_after(np.array([[0.,0,1]]),I,LEFT,cam),[[1,0,0]])
    def test_relative(self):
        x=np.array([[0.,1,-1]])
        np.testing.assert_array_equal(rays_after(x,LEFT,LEFT,F),x)
        np.testing.assert_array_equal(rays_after(x,LEFT,I,R),[[1.,1,0]])
    def test_rotation_not_commuting(self):
        up=np.array([[0.,0,1],[0,1,0],[-1,0,0]])
        r=np.array([[1.,2,3.]])
        expected=F@up.T@LEFT@F.T@r[0]
        np.testing.assert_array_equal(rays_after(r,LEFT,up,F)[0],expected)

from s2r_rate.ray import reciprocal,frontier
class Matching(TestCase):
    def test_both_directions(self):
        self.assertEqual(reciprocal([(1,4.,9.),(0,1.,3.),(1,2.,10.)],[(1,1.,4.),(2,2.,6.)]),[(1,0),(2,1)])
    def test_strict(self):
        self.assertEqual(reciprocal([(0,3.,4.)],[(0,1.,3.)]),[])
        self.assertEqual(reciprocal([(0,1.,3.)],[(0,3.,4.)]),[])
    def test_undefined(self):
        self.assertEqual(reciprocal([(0,0.,0.)],[(0,1.,3.)]),[])
    def test_not_future(self):
        self.assertEqual(frontier(np.array([0,5,10,15,18]),17,6),2)
    def test_exact(self):
        self.assertEqual(frontier(np.array([0,5,10,15,18]),17,7),2)
