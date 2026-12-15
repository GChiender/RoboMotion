import unittest
import numpy as np
from s2r_handoff import stand as s

class TestStand(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(set(s.jobs())),46)
        self.assertEqual(sum(b=='base' for _,_,b in s.jobs()),16)
    def test_reference(self):
        q=np.arange(4.)
        self.assertTrue(np.array_equal(s.reference(q,'diff'),q+[.4,-.4,.4,-.4]))
        self.assertTrue(np.array_equal(s.reference(q,'fl'),q+[.4,0,0,0]))
        for invalid in [[np.nan,1,2,3],np.ones(3),np.ones((4,1))]:
            with self.assertRaises(ValueError):s.reference(invalid,'zero')
    def test_windows(self):
        x=np.zeros((6001,2));x[5,0]=.0101
        self.assertEqual(s.quiet(x),(False,True,3.,3.))
        x[1000,1]=.0501
        self.assertEqual(s.quiet(x),(False,False,3.,500.5))
    def test_yaw_rollover(self):
        q=np.array([[np.cos(-1.57),0.,0.,np.sin(-1.57)]])
        self.assertLess(s.yaw_error(q,3.14)[0],.2)
    def test_side(self):
        y=s.side_quat(np.array([1.,0.,0.,0.]))
        np.testing.assert_allclose(y,[.5**.5,0,0,.5**.5])
