import unittest
import numpy as np
from test_control03 import roll
from core_v03.braking import Controller as Brake


class Low(unittest.TestCase):
    def test_changes_only_slow_hip(self):
        from core_v03.slow_turn import Controller

        a, b = Brake(), Controller()
        for _ in range(75):
            roll(a, (0.0, 0.0, 0.18), 1)
            roll(b, (0.0, 0.0, 0.18), 1)
        from core_v01.controller import Q_STAND, FORE

        m = [
            v.step(
                [0.0, 0.0, 0.09],
                [0.0, 0.0, -1.0],
                Q_STAND,
                np.zeros(16),
                (0.0, 0.0, 0.18),
            )
            for v in (a, b)
        ]
        np.testing.assert_allclose(
            m[1][:4, 0] - m[0][:4, 0], 0.205 * FORE * 0.09, rtol=0.0, atol=1e-12
        )
        np.testing.assert_array_equal(m[0][4:], m[1][4:])
        np.testing.assert_array_equal(m[0][:, 1:], m[1][:, 1:])

    def test_no_mixed_motion_change(self):
        from core_v03.slow_turn import Controller

        for cmd in ((0.3, 0, 0.18), (0.15, 0.05, 0.15), (0, 0.18, 0), (0, 0, 1.3)):
            a, b = Brake(), Controller()
            np.testing.assert_array_equal(roll(a, cmd, 150), roll(b, cmd, 150))
