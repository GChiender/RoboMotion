import unittest
from types import SimpleNamespace
import numpy as np
from s2r_newaisle.grip import ARMS,FIT,WHEELS,configure,check_bounds,select,hit

class GripTest(unittest.TestCase):
    def setUp(self):
        self.raw=[dict(clip=c,axis=x,arm=a,rmse=abs(a-.75)) for c in FIT for x in WHEELS for a in ARMS]
        self.m=SimpleNamespace(geom_friction=np.array([[.5,.5,.0001]]+[[.7,.7,.0001]]*4),
            geom_condim=np.array([3,1,1,1,1]),geom_priority=np.zeros(5),npair=0,
            opt=SimpleNamespace(cone=1,impratio=100.))
        self.ids=np.array([1,3,2,4])
    def test_G1_only_roll_parameters_change(self):
        configure(self.m,self.ids,2.)
        np.testing.assert_allclose(self.m.geom_friction[:,2],.002)
        np.testing.assert_allclose(self.m.geom_friction[:,1],.00001)
        np.testing.assert_allclose(self.m.geom_friction[:,0],[.5,.7,.7,.7,.7])
        np.testing.assert_equal(self.m.geom_condim,[6,1,1,1,1])
    def test_G1_baseline(self):
        configure(self.m,self.ids,0.)
        np.testing.assert_equal(self.m.geom_condim,[3,1,1,1,1])
        np.testing.assert_allclose(self.m.geom_friction[:,2],.0001)
    def test_G1_negative(self):
        with self.assertRaises(ValueError):configure(self.m,self.ids,-1.)
    def test_G1_bad_axes(self):
        with self.assertRaises(ValueError):configure(self.m,np.zeros(4,dtype=int),2.)
    def test_G1_roll_bound(self):
        check_bounds(100.,.2,2.)
        with self.assertRaises(ValueError):check_bounds(100.,.201,2.)
        with self.assertRaises(ValueError):check_bounds(0.,.1,2.)
    def test_G2_tie(self):
        self.assertEqual(select(self.raw),.5)
    def test_G2_sensitive_to_outlier(self):
        self.raw[1]['rmse']=1.
        self.assertEqual(select(list(reversed(self.raw))),1.)
    def test_G2_leak(self):
        with self.assertRaises(ValueError):select(self.raw+[dict(self.raw[0],clip='D7')])
    def test_G2_unbalanced(self):
        for rows in (self.raw[:-1],self.raw+[self.raw[0]]):
            with self.assertRaises(ValueError):select(rows)
    def test_G2_invalid(self):
        for x in [np.nan,-1,np.inf]:
            with self.assertRaises(ValueError):select([dict(self.raw[0],rmse=x)]+self.raw[1:])
    def test_G3_stable_triplet(self):
        self.assertTrue(hit((-1,-2,-3)))
        self.assertFalse(hit((1,-2,3)))
        self.assertFalse(hit((.05,.1,.1)))
        self.assertFalse(hit((1,2)))

if __name__=='__main__':unittest.main()
