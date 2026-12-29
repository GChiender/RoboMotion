import numpy as np
import unittest
from imu_quadrature import Increment, from_body, TestStand
from heading_total import Braked


class Integrator(unittest.TestCase):
    def setUp(self):
        self.g = np.array([0.0, 0.0, -1.0])
        self.r = np.array([0.0, 0.0, 0.25])

    def test_constant_rate_and_pulse(self):
        a = Increment(self.r, self.g)
        a.add(0, self.r, self.g)
        a.add(10, self.r + np.array([0, 0, 0.2]), self.g)
        a.add(20, self.r, self.g)
        a.add(30, self.r, self.g)
        self.assertAlmostEqual(a.read(1, self.r, self.g), 0.001)
        for i in (40, 50, 60, 70):
            a.add(i, self.r, self.g)
        self.assertAlmostEqual(a.read(2, self.r, self.g), 0.0)

    def test_age_and_inconsistent_packet_rejected(self):
        for t in (0, 10, 30):
            a = Increment(self.r, self.g)
            for j in (0, 10, 20, 30):
                if j != t:
                    try:
                        a.add(j, self.r, self.g)
                    except ValueError:
                        break
            with self.assertRaises(ValueError):
                a.read(1, self.r, self.g)
        a = Increment(self.r, self.g)
        for j in (0, 10, 20, 30):
            a.add(j, self.r, self.g)
        with self.assertRaises(ValueError):
            a.read(1, 2 * self.r, self.g)

    def test_future_repeated_and_invalid_frames(self):
        for t in [40, -10, 1]:
            a = Increment(self.r, self.g)
            with self.assertRaises(ValueError):
                a.add(t, self.r, self.g)
            with self.assertRaises(ValueError):
                a.add(0, self.r, self.g)
        a = Increment(self.r, self.g)
        with self.assertRaises(ValueError):
            a.add(0, self.r, np.array([0.0, 0.0, np.nan]))
        p = TestStand(60, Braked())
        self.assertGreater(p.next(0, self.r, self.g), 0)
        self.assertEqual(p.next(1, self.r, self.g), 0)
        self.assertEqual(p.status, "invalid")
        self.assertEqual(p.next(2, self.r, self.g), 0)

    def test_quaternion_reconstruction(self):
        d = np.zeros((4, 10))
        d[:, 6] = 1.0
        d[:, 5] = 0.4
        np.testing.assert_allclose(
            from_body(d), np.tile([0, 0, 0.4, 0, 0, -1.0], (4, 1))
        )
