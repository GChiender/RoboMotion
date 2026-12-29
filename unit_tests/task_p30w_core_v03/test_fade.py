import unittest
import numpy as np
from test_control03 import roll
from core_v01.__main__ import ZERO
from core_v03.idle import Controller as Hard
from core_v03.settling import Controller as Old


class Fade(unittest.TestCase):
    def test_continuity(self):
        from core_v03.fade import retained

        self.assertEqual(retained(0, 1), 1.0)
        self.assertAlmostEqual(retained(12, 1), 0.5, delta=0.002)
        for sign in (-1, 1):
            y = [retained(i, sign) for i in range(27)]
            self.assertEqual(y[-1], 0.0)
            self.assertLessEqual(max(np.diff(y)), 0.0)

    def test_limits(self):
        from core_v03.fade import Controller

        for pause, prior in ((74, Old), (75, Old), (100, Hard)):
            a, b = Controller(), prior()
            for cmd, n in [
                ((0.0, 0.0, 1.3), 150),
                (ZERO, pause),
                ((0.0, 0.0, -1.3), 100),
            ]:
                np.testing.assert_array_equal(roll(a, cmd, n), roll(b, cmd, n))

    def test_circular(self):
        from core_v03.fade import Controller, retained

        for sign in (-1, 1):
            a = Controller()
            roll(a, (0.0, 0.0, 1.3), 150)
            roll(a, ZERO, 75)
            p = a.elapsed
            roll(a, ZERO, 12)
            self.assertEqual(a.anchor_phase, p)
            roll(a, (0.0, 0.0, sign * 1.3), 1)
            self.assertAlmostEqual(
                a.offset,
                ((p + (0 if sign == 1 else 0.5) + 0.5) % 1 - 0.5) * retained(12, 1),
            )
            self.assertIsNone(a.anchor_phase)
            a.reset()
            self.assertEqual(a.idle, 0)
