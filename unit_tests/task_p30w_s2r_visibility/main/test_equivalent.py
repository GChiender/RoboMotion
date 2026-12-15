import unittest
import numpy as np
from PIL import Image
from s2r_visibility.edges import outcome,quick

class Faster(unittest.TestCase):
    def test_counterexample(self):
        self.assertEqual(quick(Image.new('RGB',(96,54),(120,92,80)),0),0)
    def test_sides(self):
        rng=np.random.default_rng(87)
        for h,w in [(54,96),(51,111),(720,1280)]:
            for hi in (45,46,49,120):
                a=rng.integers(0,hi,(h,w,3),dtype='uint8')
                for k in (0,-1):
                    b=a.copy()
                    b[:h//5+1,k,:]=121
                    for im in (Image.fromarray(a),Image.fromarray(b)):
                        self.assertEqual(quick(im,0),outcome(im,0))
    def test_worst(self):
        for code in (1,2,None,True,0):
            for im in (None,Image.new('RGB',(1279,721)),Image.new('L',(96,54))):
                self.assertEqual(quick(im,code),outcome(im,code))
