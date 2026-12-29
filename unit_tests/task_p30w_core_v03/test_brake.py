import unittest
import numpy as np
from core_v03.continuous import Controller
from test_control03 import roll


class Brake(unittest.TestCase):
    def test_no_change_outside_deceleration(self):
        from brake import Probe

        for key in ("ref", "legs", "wheels", "both"):
            a, b = Probe(key), Controller()
            for cmd, n in [((0, 0, 1.3), 100), ((0.4, 0, 0.36), 100)]:
                np.testing.assert_array_equal(roll(a, cmd, n), roll(b, cmd, n))

    def test_one_change_at_a_time(self):
        from brake import Probe

        for sign in (1.0, -1.0):
            out = []
            for key in ("ref", "legs", "wheels", "both"):
                a = Probe(key)
                roll(a, (0, 0, sign * 1.3), 100)
                out.append(roll(a, (0, 0, sign * 1.2), 1)[0])
                self.assertAlmostEqual(a.velocity[2], sign * 1.2)
            b, l, w, d = out
            np.testing.assert_array_equal(l[12:], b[12:])
            np.testing.assert_array_equal(w[:12], b[:12])
            np.testing.assert_array_equal(d[12:], w[12:])
            np.testing.assert_array_equal(d[:12], l[:12])
            np.testing.assert_array_equal(d[:, 2:], b[:, 2:])
            np.testing.assert_allclose(d[12:, 1], b[12:, 1] * 1.2 / 1.3)
