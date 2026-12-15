import unittest
import numpy as np
from display_pose import display_angles


class MeshCoordinates(unittest.TestCase):
    def test_no_alias_and_only_adjust_joint_angles(self):
        data=np.arange(23,dtype=float)
        ref=np.zeros(23)
        ref[2:4]=[.6,1.]
        ref[[7,11,15,19]]=[-.014,.038,.010,.002]
        out=display_angles(data,ref)
        self.assertFalse(np.shares_memory(out,data))
        np.testing.assert_array_equal(data,np.arange(23,dtype=float))
        np.testing.assert_array_equal(out[:7],data[:7])
        np.testing.assert_allclose(out[7:],data[7:]-ref[7:])

    def test_no_silent_broadcasting(self):
        with self.assertRaises(ValueError):
            display_angles(np.zeros(23),np.zeros(1))
