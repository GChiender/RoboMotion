from s2r_firstdiv.local import past,age,held_control
import numpy as np
import unittest
class Local(unittest.TestCase):
    def test_exclude(self):
        self.assertEqual(list(past(np.arange(8),np.arange(3,11),7)),[0,1,2,3])
    def test_empty(self):
        with self.assertRaises(ValueError):past(np.arange(8),np.arange(3,11),3)
    def test_clock(self):
        with self.assertRaises(ValueError):past(np.arange(8),np.arange(3,11)[::-1],6)
    def test_no_early(self):self.assertEqual(age(660,101,50),12)
    def test_exact(self):self.assertEqual(age(660,110,50),11)
    def test_disallow_future(self):
        with self.assertRaises(ValueError):age(10,11,1)
    def test_switch(self):
        u=np.ones((16,6))
        old=np.zeros_like(u)
        np.testing.assert_array_equal(held_control([u],old,7)[:4],old[:4])
        np.testing.assert_array_equal(held_control([u],old,7)[4:],u[4:])
        np.testing.assert_array_equal(held_control([u],old,8),u)
    def test_2nd(self):
        u=np.ones((16,6))
        np.testing.assert_array_equal(held_control([u,u*2],u*0,40)[:4],u[:4])
    def test_no_future_tape(self):
        with self.assertRaises(ValueError):held_control([np.ones((16,6))]*2,np.zeros((16,6)),3)
