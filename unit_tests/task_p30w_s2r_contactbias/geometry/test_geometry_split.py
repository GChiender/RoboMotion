import unittest
import numpy as np
from s2r_contactbias.geometry_math import matrix,solve,infer
class Tests(unittest.TestCase):
    def setUp(self):
        self.r=np.eye(3)
        self.t=np.diag([-1.,-1.,1.])
        self.b=np.array([.01,.03,-.02,.02])
    def test_stack(self):
        np.testing.assert_allclose(matrix(self.t,'both'),np.c_[np.eye(2),-np.eye(2)])
    def test_one(self):
        np.testing.assert_allclose(matrix(self.t,'world'),-np.eye(2))
    def test_same_heading(self):
        with self.assertRaises(ValueError):solve('both',[(self.r,[.01,.02])]*5)
    def test_solution(self):
        np.testing.assert_allclose(solve('both',[(self.r,[-.01,.05]),(self.t,[.03,.01])]),self.b)
    def test_infer(self):
        n=infer(self.t,self.b)
        np.testing.assert_allclose(n[:2],[.03,.01])
        self.assertAlmostEqual(np.linalg.norm(n),1.)
    def test_invalid(self):
        with self.assertRaises(ValueError):infer(self.t,[2.,3.,1.,0.])
    def test_mode(self):
        with self.assertRaises(ValueError):matrix(self.r,'oracle')
