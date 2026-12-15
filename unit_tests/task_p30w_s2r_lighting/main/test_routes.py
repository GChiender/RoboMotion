from unittest import TestCase
import numpy as np
from s2r_lighting.routes import slice_route
class RouteDisplay(TestCase):
    def test_stride_and_lens(self):
        q=np.zeros((56,7));q[:,0]=np.arange(56);q[:,3]=1
        c=np.zeros((55,3))
        result=slice_route(q,c,1000)
        self.assertEqual([r[0] for r in result],[-1000,-800,-600,-400,-200,0])
        self.assertEqual(result[-1][1:6],[50.,0.,0.,49.56,0.])
    def test_misaligned(self):
        with self.assertRaises(ValueError):slice_route(np.zeros((14,7)),np.ones((14,3)),0)
    def test_missing(self):
        self.assertEqual(slice_route(None,None,None),[])
