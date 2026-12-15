import unittest
import numpy as np
from s2r_async.grade_stand import stand


class Stand(unittest.TestCase):
    def setUp(self):
        self.m=np.zeros((16,6))
        self.m[-4:]=[0,0,0,0,5,60]
        self.q=np.arange(4,dtype=float)
    def test_same(self):
        np.testing.assert_array_equal(stand(self.m,self.q,'base'),self.m)
    def test_position(self):
        y=stand(self.m,self.q,'elastic')
        np.testing.assert_array_equal(y[-4:,0],self.q)
        self.assertTrue((y[-4:,3]==8).all())
        self.assertFalse(self.m[:,3].any())
    def test_damping(self):
        self.assertTrue((stand(self.m,self.q,'damp')[-4:,4]==12).all())
    def test_movement(self):
        self.m[-1,1]=.1
        with self.assertRaises(ValueError):stand(self.m,self.q,'elastic')
    def test_bad_anchor(self):
        with self.assertRaises(ValueError):stand(self.m,[0,0,0,float('nan')],'elastic')
