import unittest
import numpy as np
from s2r_drift import yaw_audit

class TestPhysical(unittest.TestCase):
    def test_inclusive(self):
        left=np.zeros((26,13));v=np.zeros(26)
        left[0,8]=.01001
        r=yaw_audit.still(left,v,v)
        self.assertFalse(r[24])
        self.assertTrue(r[25])
        left[0,8]=.01;left[0,10]=.05
        self.assertTrue(yaw_audit.still(left,v,v)[24])
        left[0,11]=.001
        self.assertFalse(yaw_audit.still(left,v,v)[24])
