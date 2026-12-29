import unittest
import numpy as np
from core_v03.continuous import Controller as Core31
from test_control03 import roll
from brake import Probe


class Stop(unittest.TestCase):
    def make(self):
        from core_v03.braking import Controller

        return Controller()

    def test_variable_speed_and_stop(self):
        c = self.make()
        b = Probe("both")
        for speed, n in [
            (1.3, 95),
            (1.25, 1),
            (0.86, 1),
            (0.35, 1),
            (0.0, 32),
            (-1.3, 130),
        ]:
            a = roll(c, (0.0, 0.0, speed), n)
            z = roll(b, (0.0, 0.0, speed), n)
            np.testing.assert_array_equal(a, z)
        self.assertGreater(c.modified, 0)

    def test_partial_recovery_uses_original_blend_rate(self):
        c = self.make()
        roll(c, (0.0, 0.0, 1.3), 90)
        roll(c, (0.0, 0.0, 0.25), 11)
        scale = c.scale
        self.assertAlmostEqual(scale, 0.25 / 1.3)
        roll(c, (0.0, 0.0, 0.25), 1)
        self.assertAlmostEqual(c.scale, scale + 0.08)
        roll(c, (0.0, 0.0, 0.25), 15)
        self.assertEqual(c.scale, 1.0)
        c.reset()
        self.assertEqual(c.modified, 0)

    def test_mixed_and_low_rates(self):
        for cmd in [(0, 0, 0.36), (0.15, 0, 1.3), (0, 0.1, 0)]:
            c, old = self.make(), Core31()
            for req in (cmd, (0.0, 0.0, 0.0)):
                np.testing.assert_array_equal(roll(c, req, 80), roll(old, req, 80))
            self.assertEqual(c.modified, 0)

    def test_no_attention_to_future(self):
        c = self.make()
        roll(c, (0.0, 0.0, -1.3), 150)
        with self.assertRaises(ValueError):
            roll(c, (0.0, 0.0, float("nan")), 1)
        self.assertEqual(c.scale, 1.0)
        self.assertEqual(c.modified, 0)
