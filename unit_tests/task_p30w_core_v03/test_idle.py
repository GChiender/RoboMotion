import unittest
import numpy as np
from test_control03 import roll
from core_v03.settling import Controller as Baseline
from core_v01.controller import Q_STAND
from core_v01.__main__ import ZERO


class Idle(unittest.TestCase):
    def test_count_only_zero_walk(self):
        from core_v03.idle import Controller

        c = Controller()
        a = Baseline()
        for cmd, n in [((0.0, 0.0, 1.3), 150), (ZERO, 74)]:
            np.testing.assert_array_equal(roll(c, cmd, n), roll(a, cmd, n))
        self.assertEqual(c.direction, 1)
        self.assertEqual(c.expiries, 0)
        np.testing.assert_array_equal(roll(c, ZERO, 1), roll(a, ZERO, 1))
        self.assertEqual(c.direction, 0)
        self.assertEqual(c.expiries, 1)
        self.assertEqual(a.direction, 1)
        np.testing.assert_array_equal(roll(c, ZERO, 85), roll(a, ZERO, 85))
        self.assertEqual(c.expiries, 1)
        c.reset()
        self.assertEqual(c.expiries, 0)

    def test_motion_and_invalid_input(self):
        from core_v03.idle import Controller

        c = Controller()
        roll(c, (0.0, 0.0, -1.3), 150)
        roll(c, ZERO, 74)
        with self.assertRaises(ValueError):
            roll(c, (0.0, 0.0, 1.31), 1)
        self.assertEqual(c.idle, 74)
        c.step((0.3, 0.0, 0.0), (0.0, 0.0, -1.0), Q_STAND, np.zeros(16), ZERO)
        roll(c, ZERO, 9)
        self.assertEqual(c.direction, -1)
        roll(c, ZERO, 1)
        self.assertEqual(c.direction, 0)
        self.assertEqual(c.expiries, 1)

    def test_restart_interrupts_wait(self):
        from core_v03.idle import Controller

        c = Controller()
        a = Baseline()
        for cmd, n in [
            ((0.0, 0.0, -1.3), 150),
            (ZERO, 73),
            ((0.0, 0.0, 1.3), 150),
            (ZERO, 69),
        ]:
            np.testing.assert_array_equal(roll(c, cmd, n), roll(a, cmd, n))
        self.assertEqual(c.expiries, 0)
        roll(c, ZERO, 1, "stand")
        self.assertEqual(c.idle, 0)
        self.assertEqual(c.direction, 0)
