import unittest
import math

import numpy as np
from posture_trial import full, origin_rays
from s2r_obstruction.optic_camera import render
from s2r_obstruction.optic import read_rgb


class FullTest(unittest.TestCase):
    def setUp(self):
        self.room = {'size':[10,9],'boxes':[[6,3.5,7,4.2,1.2]]}
        self.leg = [[1,2],[4,3]]

    def test_level(self):
        h = math.atan2(1,3)
        pose = [4,3,.48,math.cos(h/2),0,0,math.sin(h/2)]
        for signal in ('open','closed','occluded'):
            ref = render(self.room,self.leg,(4,3,h),signal)
            other = full(self.room,self.leg,pose,signal)
            self.assertEqual(read_rgb(ref),read_rgb(other))
            np.testing.assert_array_equal(ref[:,:,0]>205,other[:,:,0]>205)
            np.testing.assert_array_equal(ref[:,:,1]>202,other[:,:,1]>202)

    def test_rotates_lever(self):
        h = math.pi/2
        xyz,_ = origin_rays([4.,3.,.6,math.cos(h/2),0.,math.sin(h/2),0.])
        np.testing.assert_allclose(xyz,[4.12,3.,.18])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            origin_rays([4,3,.5,1.,0.,2.,0.])

    def test_high(self):
        result = full(self.room,self.leg,[4.,3.,1.6,1.,0.,0.,0.],'open')
        self.assertEqual('unknown',read_rgb(result)['reading'])
