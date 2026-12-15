import unittest
import numpy as np

class TestRegions(unittest.TestCase):
    def test_different_rows(self):
        from s2r_clock.image_regions import bands
        a=np.random.default_rng(11).integers(0,255,(180,320),dtype=np.uint8)
        b=a.copy()
        for y,d in zip([32,76,120],[9,-17,5]):
            b[y-16:y+16]=np.roll(a[y-16:y+16],d,axis=1)
        r=bands(a,b)
        for (x,n),expected in zip(r,[9,-17,5]):
            self.assertEqual(n,4)
            self.assertAlmostEqual(x,expected,delta=.03)
    def test_missing(self):
        from s2r_clock.image_regions import bands
        empty=np.zeros((180,320),np.uint8)
        self.assertEqual(bands(empty,empty),[(0.,0)]*3)
