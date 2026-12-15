import math
import unittest
import numpy as np
from s2r_transfer.pose import pose_at


def q(x=0., yaw=0.):
    return np.array([x,0.,.6, math.cos(yaw/2),0.,0.,math.sin(yaw/2)])


class Pose(unittest.TestCase):
    def test_historical(self):
        a = [q(i) for i in range(8)]
        np.testing.assert_array_equal(pose_at(a, 6, 0), a[1])
        np.testing.assert_array_equal(pose_at(a, 0, 0), a[-1])
        with self.assertRaises(ValueError):
            pose_at(a, 8, 0)

    def test_spatial(self):
        source = q(1.,math.radians(179))
        est = pose_at([source],0,1)
        self.assertAlmostEqual(est[0],1.04)
        self.assertAlmostEqual(est[1],-.03)
        np.testing.assert_allclose(est[3:], q(1.,math.radians(181))[3:])
        self.assertAlmostEqual(source[0],1.)
