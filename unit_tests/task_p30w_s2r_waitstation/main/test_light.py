import numpy as np
from unittest import TestCase
from s2r_waitstation.light import overlay
class Cover(TestCase):
    def test_only_front_on_grid(self):
        a=np.zeros((54,96,3),np.uint8)
        for mode in ['ramp','guard']:
            for cam,t in [(0,129200),(0,130000),(1,129300),(1,129900)]:
                self.assertTrue(np.array_equal(a,overlay(a,cam,t,mode)))
            for t in (129300,129600,129900):
                b=overlay(a,0,t,mode)
                self.assertEqual(np.count_nonzero(b),54*12*3)
                self.assertTrue((b[:,:84]==0).all())
                self.assertTrue(np.all(b[-1,-1]>b[0,-1]))
            self.assertFalse(a.any())
    def test_no_intervention(self):
        a=np.ones((54,96,3),np.uint8)
        self.assertTrue(np.array_equal(a,overlay(a,0,129300,'light')))
    def test_bad_clock(self):
        for cam,t,k in [(2,100,'guard'),(0,-100,'ramp'),(1,1,'guard'),(0,100,'live')]:
            with self.assertRaises(ValueError):overlay(None,cam,t,k)
