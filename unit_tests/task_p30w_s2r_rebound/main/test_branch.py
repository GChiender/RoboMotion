import unittest
import numpy as np
from s2r_rebound.branch import change,world_force
class Switch(unittest.TestCase):
    def setUp(self):
        self.old=np.ones((16,6));self.now=np.zeros((16,6));self.now[-4:,4]=12
    def test_first(self):
        new=change(self.now,self.old,0,5,True)
        np.testing.assert_allclose(new[:12,0],.8)
        np.testing.assert_array_equal(new[-4:,1],0)
        np.testing.assert_array_equal(new[-4:,4],5)
        np.testing.assert_array_equal(self.now[:12,0],0)
    def test_fifth(self):np.testing.assert_array_equal(change(self.now,self.old,4,12,True),self.now)
    def test_late(self):np.testing.assert_array_equal(change(self.now,self.old,7,12,True),self.now)
    def test_only_gain(self):np.testing.assert_array_equal(change(self.now,self.old,3,5,False)[-4:,4],5)
    def test_bad_gain(self):
        with self.assertRaises(ValueError):change(self.now,self.old,0,9,True)
    def test_moving(self):
        self.now[-3,1]=.1
        with self.assertRaises(ValueError):change(self.now,self.old,0,12,True)
    def test_contact_normal(self):np.testing.assert_allclose(world_force((0,5),np.eye(3)[[2,0,1]],[4,2,1]),[2,1,4])
    def test_ground_second(self):np.testing.assert_allclose(world_force((5,0),np.eye(3),[4,2,1]),[-4,-2,-1])
    def test_no_ground(self):
        with self.assertRaises(ValueError):world_force((8,4),np.eye(3),[1,2,3])
