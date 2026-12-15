import unittest
import numpy as np
from s2r_drift.parallax_math import decide, blend, cells, angular, residual
class Control(unittest.TestCase):
    def setUp(self):
        self.x=np.array([(x,y) for x in range(40,608,24) for y in range(30,290,23)],dtype=float)
    def test_mid(self):np.testing.assert_equal(blend(np.array([1.]),np.array([7.]),.25),[2.5])
    def test_future(self):
        with self.assertRaises(ValueError):blend(1.,2.,1.000001)
    def test_both(self):self.assertEqual(decide([2,3],[1,2]),1)
    def test_tie(self):self.assertEqual(decide([1,3],[1,2]),0)
    def test_one(self):self.assertEqual(decide([2,1],[1,2]),0)
    def test_lost(self):self.assertEqual(decide([None,1],[1,2]),-1)
    def test_grid(self):self.assertEqual(len(set(cells(self.x))),24)
    def test_scale(self):self.assertAlmostEqual(angular(2,720),.5)
    def test_sparse(self):self.assertIsNone(residual(self.x[:12],self.x[:12])['h50'])
    def test_plane(self):self.assertLess(residual(self.x,self.x+[6.,3.])['h50'],.0001)
    def test_two_layers(self):
        b=self.x.copy();b[::2,0]+=4.
        self.assertGreater(residual(self.x,b)['h50'],.45)
    def test_projective(self):
        a=self.x;b=(a+[3.,1.])/(1+.0001*a[:,0:1])
        self.assertLess(residual(a,b)['h50'],.0001)
