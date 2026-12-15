import unittest
import numpy as np
from types import SimpleNamespace
from s2r_sameworld.dynamics import R,W,footprint

class Preserve(unittest.TestCase):
    def setUp(self):
        self.ids=np.array([2,4,1,3])
        self.m=SimpleNamespace(geom_size=np.array([[0.,0.,.05]]+[[R,W,0.]]*4))
        self.ref=self.m.geom_size.copy()

    def test_order(self):
        w=np.arange(1,5)*.005
        with footprint(self.m,self.ids,np.full(4,.107),w):
            np.testing.assert_array_equal(self.m.geom_size[self.ids,1],w)
            np.testing.assert_array_equal(self.m.geom_size[0],self.ref[0])
        np.testing.assert_array_equal(self.m.geom_size,self.ref)

    def test_error(self):
        with self.assertRaises(RuntimeError):
            with footprint(self.m,self.ids,np.full(4,.107),np.full(4,.01)):
                self.m.geom_size[2,0]=.1
                raise RuntimeError()
        np.testing.assert_array_equal(self.m.geom_size,self.ref)

    def test_invalid(self):
        for ids,r,w in [([2,4,1,1],.107,.01),([2,4,1,3],.109,.01),([0,1,2,3],.107,.01),
                        ([1,2,3,4],.107,.026),([2,4,1,3],np.nan,.02),([1,2,3,4],.1,0.)]:
            with self.assertRaises(ValueError):
                with footprint(self.m,np.array(ids),np.full(4,r),np.full(4,w)):pass
        np.testing.assert_array_equal(self.m.geom_size,self.ref)
