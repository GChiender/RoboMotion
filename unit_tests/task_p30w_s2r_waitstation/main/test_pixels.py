import unittest
import numpy as np
from PIL import Image
from s2r_waitstation.testview import rescore,scores
from s2r_waitstation.edge_guard import guard
from s2r_waitstation.light import overlay

class Independent(unittest.TestCase):
    def test_batch(self):
        rgb=np.random.default_rng(61).integers(80,140,(6,54,96,3),dtype=np.uint8)
        for i in (0,1,2):rgb[i]=overlay(rgb[i],0,129300,'ramp')
        rgb[1,5:10,5:10]=[220,20,20]
        rgb[2]=0
        raw,votes=rescore(rgb,True)
        self.assertEqual(list(raw[:3]),[0,1,2])
        self.assertEqual(list(votes[:3]),[2,1,2])
        self.assertEqual(list(votes),[guard(Image.fromarray(x),int(t)) for x,t in zip(rgb,raw)])
        self.assertEqual(scores(rgb,True)[1][0],0)
    def test_no_lookout(self):
        rgb=np.full((10,54,96,3),96,dtype=np.uint8)
        self.assertTrue(np.array_equal(rescore(rgb,False),scores(rgb,False)))
