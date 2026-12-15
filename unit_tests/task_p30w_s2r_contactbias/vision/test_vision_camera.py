import unittest
import numpy as np
from s2r_contactbias.vision_camera import rays,depth

class Tilt(unittest.TestCase):
    def setUp(self):
        self.a=rays((4,4),[[1,2],[3,2]],'a')
        self.b=rays((4,4),[[1,2],[3,2]],'b')
    def test_narrow(self):
        box=[[1.9975,1.9975,2.0025,2.0025,1.]]
        self.assertEqual(int(depth(self.a,box).min()),3600)
        self.assertEqual(int(depth(self.b,box).min()),2600)
    def test_occlusion(self):
        box=[[1.99,1.99,2.01,2.01,1.],[1.95,1.95,2.05,2.05,.2]]
        self.assertTrue(np.array_equal(depth(self.b,box),depth(self.b,box[::-1])))
        self.assertEqual(int(depth(self.b,box).min()),2600)
    def test_side(self):
        result=depth(self.b,[[2.023,2.023,2.027,2.027,.7]])
        self.assertIn(3060,result)
    def test_empty(self):
        self.assertTrue(np.all(depth(self.b,[])==3600))
    def test_negative(self):
        with self.assertRaises(ValueError):rays((4,4),[[1,2],[3,2]],'c')
    def test_separate_angle_and_shift(self):
        size=(4,4)
        leg=[[1,2],[3,2]]
        shift=rays(size,leg,'shift')
        tilt=rays(size,leg,'tilt')
        square=[[1.9975,1.9975,2.0025,2.0025,1.]]
        self.assertEqual(shift[2],0.)
        self.assertEqual(tilt[2],.05)
        self.assertEqual(int(depth(shift,square).min()),2600)
        self.assertGreater(int(depth(tilt,square).min()),2600)
