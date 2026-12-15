from unittest import TestCase
import numpy as np
from s2r_mapshift.contact_solver import solve_pair, grid, budget

class Contact(TestCase):
    def test_gravity(self):
        p=np.array([[.02,0,0,0,0,0,0,0,0],[0,.02,0,0,0,0,0,0,0]])
        target=budget(10.,p,np.zeros(9),np.zeros(9))
        np.testing.assert_allclose(target,[1.962,1.962])
    def test_relative(self):
        p=np.full((2,9),.02/9.)
        z=np.r_[0.,0.,0.,0.,.1,0.,0.,0.,-.2]
        target=budget(10.,p,np.zeros(9),z)
        np.testing.assert_allclose(target,[2.962,-1.038])
    def test_grid(self):
        c=grid()
        self.assertEqual(len(c),256)
        self.assertEqual(len(set(map(tuple,c))),256)
        np.testing.assert_allclose(c[26],[.001,.010])
        np.testing.assert_allclose(c[-1],[.015,.015])
    def test_decision(self):
        p=np.array([[1.,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,1.]])
        forces=np.full((256,9),57.)
        forces[3,[0,-1]]=[40.,60.]
        forces[8,[0,-1]]=[50.,50.]
        idx,score,imp=solve_pair(p,forces,np.array([50.,50.]))
        self.assertEqual(idx,8)
        self.assertEqual(score[3],200.)
        np.testing.assert_equal(imp[8],[50.,50.])
    def test_bad_force(self):
        with self.assertRaises(ValueError):solve_pair(np.ones((2,9)),np.full((256,9),-1.),np.ones(2))
