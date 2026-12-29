import unittest
import numpy as np
from test_control03 import roll
from core_v03.braking import Controller as Brake
from core_v01.controller import Q_STAND
from core_v01.__main__ import experiment, simulate


class TestSettling(unittest.TestCase):
    def test_bound(self):
        from core_v03.settling import hip_reference

        v = np.array([1.0, -1.5, -0.1, 0.2])
        x = np.array([0.2, -0.3, 0, 0.1])
        u = np.tile([0.0, 0.0, 0.0, 1000.0, 52.0, 110.0], (4, 1))
        u[:, 0] = x + np.array([0.5, -0.3, 0.0, 0.0])
        u[1, 2] = 0.2
        y = hip_reference(u, x, v)
        np.testing.assert_array_equal(u[2:, 0], y[2:])
        for age in (0.0, 0.006, 0.026):
            a = 1000.0 * (y - x - age * v) - 52 * v + u[:, 2]
            self.assertLessEqual(max(abs(a)), 110 * 20 / 26 + 1.0e-9)
        self.assertLessEqual(
            max(abs(1000.0 * (y - x) + u[:, 2])), 110 * 20 / 26 + 1.0e-9
        )
        with self.assertRaises(ValueError):
            hip_reference(u, x, np.ones(4) * 10.0)

    def test_start_and_clear(self):
        from core_v03.settling import Controller

        ctl = Controller()
        roll(ctl, (0.0, 0.0, 0.18), 28)
        self.assertTrue(len(ctl.buffer.data))
        self.assertEqual(ctl.filtered, 0)
        roll(ctl, (0.0, 0.0, 0.18), 85)
        self.assertGreater(ctl.filtered, 0)
        roll(ctl, (0.0, 0.0, -0.18), 1)
        self.assertEqual(len(ctl.buffer.data), 0)
        roll(ctl, (0.0, 0.0, -0.18), 97)
        roll(ctl, (0.2, 0.0, -0.18), 1)
        self.assertEqual(len(ctl.buffer.data), 0)
        ctl.reset()
        self.assertFalse(ctl.armed)
        self.assertFalse(ctl.hip_touched.any())

    def test_inactive(self):
        from core_v03.settling import Controller

        for w in (0.03, 0.21, 0.24, -0.33, 0.36, 1.3):
            x = Controller()
            y = Brake()
            for u, mode in [((0.0, 0.0, w), "walk"), ((0.0, 0.0, 0.0), "stand")]:
                np.testing.assert_array_equal(
                    roll(x, u, 180, mode), roll(y, u, 180, mode)
                )
            self.assertEqual(x.filtered, 0)

    def test_stop_constraints(self):
        from core_v03.settling import Controller

        ctl = Controller()
        roll(ctl, (0.0, 0.0, 0.0), 65, "stand")
        ctl.armed = True
        pos = Q_STAND.copy()
        pos[2] = -0.080
        u = ctl.step(
            np.zeros(3),
            np.array([0.0, 0.0, -1.0]),
            pos,
            np.zeros(16),
            (0.0, 0.0, 0.0),
            "stand",
        )
        np.testing.assert_array_equal(ctl.hip_touched, [0, 0, 1, 0])
        self.assertLess(u[2, 0], Q_STAND[2])
        self.assertEqual(u[2, 3], 1000.0)
        self.assertEqual(u[2, 5], 110.0)
        roll(ctl, (0.0, 0.0, 0.0), 1, "stand")
        self.assertFalse(ctl.armed)
        v = simulate(
            *experiment("custom", (0.0, 0.0, -0.18), 5.0), controller=Controller()
        )
        self.assertEqual(int(v["saturation"][-1].sum()), 0)
