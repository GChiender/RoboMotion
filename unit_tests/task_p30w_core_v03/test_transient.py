import unittest
import numpy as np
from core_v01.__main__ import simulate, experiment
from core_v03.settling import Controller as Control
from core_v03.continuous import Controller as Fast
from test_control03 import roll


class TestDuration(unittest.TestCase):
    def test_gain(self):
        from core_v03.transient import share

        self.assertEqual(share(0.0), 0.0)
        self.assertEqual(share(0.5), 0.0)
        self.assertEqual(share(0.75), 0.5)
        self.assertEqual(share(1.0), 1.0)
        self.assertEqual(share(3.0), 1.0)

    def test_long(self):
        from core_v03.transient import Controller

        for w in (0.18, -0.36, 0.45, -1.3):
            steps = experiment("custom", (0.0, 0.0, w), 3.0)
            a = simulate(*steps, controller=Controller())
            b = simulate(*steps, controller=Control())
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_short(self):
        from core_v03.transient import Controller

        a, b = Controller(), Fast()
        for v, n, mode in [(1.3, 8, "walk"), (0.0, 75, "stand")]:
            np.testing.assert_array_equal(
                roll(a, (0.0, 0.0, v), n, mode), roll(b, (0.0, 0.0, v), n, mode)
            )
        self.assertEqual(a.dwell, 0.0)
        self.assertFalse(a.partial)
        self.assertEqual(a.scale, 1.0)

    def test_interrupted(self):
        from core_v03.transient import Controller

        a = Controller()
        roll(a, (0.0, 0.0, 1.3), 21)
        roll(a, (0.0, 0.0, 0.0), 1)
        self.assertTrue(a.partial)
        self.assertLess(a.scale, 1.0)
        roll(a, (0.1, 0.0, 0.0), 1)
        self.assertFalse(a.partial)
        self.assertEqual(a.scale, 1.0)
        a.reset()
        self.assertEqual(a.dwell, 0.0)

    def test_reverse_and_validation(self):
        from core_v03.transient import Controller

        a = Controller()
        roll(a, (0.0, 0.0, -1.3), 18)
        old = a.dwell
        with self.assertRaises(ValueError):
            roll(a, (0.0, 0.0, -0.4), 1, "sit")
        self.assertEqual(a.dwell, old)
        roll(a, (0.0, 0.0, -0.3), 1)
        self.assertTrue(a.partial)
        roll(a, (0.0, 0.0, 0.9), 1)
        self.assertFalse(a.partial)
        self.assertEqual(a.scale, 1.0)
        self.assertEqual(a.anchor, 0.0)
