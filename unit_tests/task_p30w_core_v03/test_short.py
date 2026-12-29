import unittest
import numpy as np


class OpenLoop(unittest.TestCase):
    def test_per_axis_past_only(self):
        from short import indices

        t = np.arange(20, dtype=np.int64) * 2_000_000
        s = np.array([6_000_000, 7_999_999, 8_000_000], dtype=np.int64)
        d = np.array([8, 0])
        a = indices(t, s, d)
        np.testing.assert_array_equal(a, [[1, 3], [1, 3], [2, 4]])
        with self.assertRaises(ValueError):
            indices(t, np.array([0]), d)
        with self.assertRaises(ValueError):
            indices(t, s, np.array([-1, 0]))
        with self.assertRaises(ValueError):
            indices(t[::-1], s, d)

    def test_match_imu_at_measured_instant(self):
        from short import lookup

        y = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]])
        np.testing.assert_array_equal(
            lookup(y, np.array([0, 250000, 1000000])), [[0, 1], [0.5, 2], [2, 5]]
        )
        with self.assertRaises(ValueError):
            lookup(y, np.array([-2000]))
        with self.assertRaises(ValueError):
            lookup(y, np.array([1000001]))

    def test_command_change_excludes_heartbeat(self):
        from short import changes

        y = np.zeros((5, 16, 7))
        y[:, :, 6] = np.arange(5)[:, None]
        y[1:, 0, 5] = 1
        y[3:, 4, 0] = 1
        np.testing.assert_array_equal(changes(y), [1, 3])

    def test_same_pd_as_plant(self):
        from short import torque

        z = np.zeros((16, 6))
        z[:] = [0.2, 0.4, -2.0, 10.0, 3.0, 1.9]
        x, mask = torque(z, np.ones(16) * 0.1, np.zeros(16))
        np.testing.assert_allclose(x, 0.2)
        self.assertFalse(mask.any())
        x, mask = torque(z, np.ones(16), np.zeros(16))
        np.testing.assert_allclose(x, -1.9)
        self.assertTrue(mask.all())
