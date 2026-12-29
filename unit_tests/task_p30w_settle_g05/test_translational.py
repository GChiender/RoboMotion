import unittest
import numpy as np
from translational import rotate, world_velocity, estimate


class Planar(unittest.TestCase):
    def test_wall_clock_and_axis(self):
        down = np.array([0.0, 0.0, -1.0])
        rot = rotate(down, np.array([1.0, 0.0, 0.0]), 0.004)
        np.testing.assert_allclose(rot, [0.0, -np.sin(0.004), -np.cos(0.004)])
        np.testing.assert_allclose(
            rotate(rot, np.array([1.0, 0.0, 0.0]), -0.004), down, atol=1e-14
        )
        with self.assertRaises(ValueError):
            rotate(down, np.zeros(3), 0.021)

    def test_sensor_and_world_directions(self):
        for yaw in (0, 0.6, np.pi / 2, np.pi):
            w = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
            v = world_velocity(w, np.array([0.16, 0.0]))
            np.testing.assert_allclose(
                v, [0.16 * np.cos(yaw), 0.16 * np.sin(yaw)], atol=1e-12
            )
        with self.assertRaises(ValueError):
            world_velocity(
                np.array([0.5**0.5, 0.5**0.5, 0.0, 0.0]), np.array([0.0, 0.15])
            )
        with self.assertRaises(ValueError):
            world_velocity(np.ones(4), np.zeros(2))
