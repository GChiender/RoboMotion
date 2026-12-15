"""Additional regression checks for saved-range, hold and timing stress cases."""
import unittest
import numpy as np
from s2r_dispatch.uncertainty_margin import authorization
from s2r_dispatch.uncertainty_range import challenge
from s2r_dispatch.uncertainty_motion import monitor

class Replay(unittest.TestCase):
    def test_pad(self):
        self.assertTrue(authorization(True,True,.078,0.,.2))
        self.assertFalse(authorization(True,True,.079,0.,.2))
        self.assertFalse(authorization(True,True,.01,4.5,.2))
    def test_two(self):
        a=np.array([1,0,0,1],bool);b=np.array([0,1,0,1],bool)
        np.testing.assert_array_equal(authorization(a,b,.02,1.,.2),[False,False,False,True])
    def test_range(self):
        x=np.array([[0,201,7999],[201,201,7999]],dtype=np.uint16)
        np.testing.assert_array_equal(challenge(x,'minus20')[0],[0,0,7979])
        np.testing.assert_array_equal(challenge(x,'plus20')[0],[0,221,0])
        self.assertEqual(challenge(x,'front')[1].sum(),0)
        self.assertEqual(x[1,0],201)
    def test_low_drift(self):
        p=np.zeros((40,3))
        p[:,0]=np.arange(40)*.02*.009
        v,g=monitor(p,np.zeros(40),26)
        self.assertLessEqual(v[-1],.01)
        self.assertTrue(np.isinf(v[26]))
        self.assertTrue(np.isfinite(v[27]))
    def test_quick_motion(self):
        p=np.zeros((40,3));p[-1,0]=.009*.02
        self.assertGreater(monitor(p,np.zeros(40),26)[0][-1],.01)
