import unittest
import numpy as np
from s2r_hipphase.guard_depth import footprint,project,observe

class Depth(unittest.TestCase):
    def setUp(self):
        self.size=(5,4)
        self.leg=[[1.,1.],[3.,1.],[3.,3.]]
        self.mask=footprint(self.size,self.leg)

    def test_surface(self):
        d=project(self.size,[[2.,.95,2.10,1.05,1.]],42)
        self.assertEqual(d.shape,(160,200))
        self.assertTrue(2595<=int(d[40,80])<=2605)
        self.assertEqual(observe(self.mask,d)[0],'occupied')

    def test_bend(self):
        for x,y in [(2.,1.),(3.,2.5),(3.4,3.4),(.3,1.)]:
            d=project(self.size,[[x,y,x+.1,y+.1,1.]],42)
            self.assertEqual(observe(self.mask,d)[0],'occupied')

    def test_free(self):
        d=project(self.size,[[1.,2.,1.1,2.1,1.]],125)
        self.assertEqual(observe(self.mask,d)[0],'clear')
        d[0,0]=0
        self.assertEqual(observe(self.mask,d)[0],'clear')

    def test_low(self):
        d=project(self.size,[[1.,.95,1.20,1.05,.04]],17)
        self.assertEqual(observe(self.mask,d)[0],'unknown')

    def test_hole(self):
        d=project(self.size,[],42)
        d[40,80]=0
        self.assertEqual(observe(self.mask,d)[0],'unknown')

    def test_bad(self):
        for d in [None,np.zeros((10,10)),np.ones(self.mask.shape)*3600,np.ones(self.mask.shape,dtype='uint16')*4000]:
            self.assertEqual(observe(self.mask,d)[0],'unknown')

    def test_bounds(self):
        for leg in [[[1,1],[1,1]],[[0.01,1],[1.,1]],[[1,2],[float('nan'),2]],[[1,2]]]:
            with self.assertRaises(ValueError):footprint(self.size,leg)

    def test_repeatability(self):
        a,b,c=[project(self.size,[],i) for i in (1,1,2)]
        self.assertTrue(np.array_equal(a,b))
        self.assertFalse(np.array_equal(a,c))
