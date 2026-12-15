import unittest
import numpy as np
from s2r_mapshift.sync_peak import cadence,touches,consensus
from scipy.spatial.transform import Rotation as R

class Peak(unittest.TestCase):
    def test_steps(self):
        t=np.arange(5)*5000000;w=np.array([[0.,0.,-1.]]*5)
        q=R.from_euler('Z',[0,-.005,-.0075,-.015,-.020]).as_quat()
        np.testing.assert_equal(cadence(t,w,q),[0,-1,1,0])
        self.assertFalse(cadence(t,w*.01,q).any())
        self.assertFalse(cadence(t*2,w,q).any())
    def test_intersection(self):
        t=np.array([10,15,20,25])
        flags=np.array([0,1,0])
        self.assertEqual(touches(t,flags,11,15),0)
        self.assertEqual(touches(t,flags,20,25),0)
        self.assertEqual(touches(t,flags,14,16),1)
    def test_joint(self):
        a=consensus([.4,.9,-.1],[.2,.8,.1])
        self.assertEqual((a['agree'],a['agree_over06']),(3,1))
        a=consensus([1.,1.],[-1.,-1.])
        self.assertEqual((a['agree'],a['agree_over06']),(0,0))
