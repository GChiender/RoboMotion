import unittest
import numpy as np
from test_control03 import roll
from core_v03.braking import Controller as Brake


class Single(unittest.TestCase):
    def make(self):
        from core_v03.phase_feedback import Controller

        return Controller()

    def test_full_mixed_frozen(self):
        for speed in (0.03, 0.21, 0.24, 0.3, 0.36, 1.3):
            u = (0.0, 0.0, speed)
            a, b = self.make(), Brake()
            np.testing.assert_array_equal(roll(a, u, 180), roll(b, u, 180))
            self.assertEqual(a.filtered, 0)
            self.assertLessEqual(len(a.buffer.data), 150)

    def test_real_errors_only(self):
        a = self.make()
        roll(a, (0.0, 0.0, 0.18), 150)
        self.assertGreater(a.filtered, 0)
        size = a.filtered
        roll(a, (0.0, 0.0, 0.12), 1)
        self.assertEqual(a.filtered, size)
        self.assertLessEqual(len(a.buffer.data), 1)
        roll(a, (0.1, 0.0, 0.12), 60)
        self.assertEqual(len(a.buffer.data), 0)
        roll(a, (0.0, 0.0, 0.0), 90, "stand")
        self.assertEqual(len(a.buffer.data), 0)
        a.reset()
        self.assertEqual(a.filtered, 0)

    def test_half_cycle_cancel_and_constant_error(self):
        from core_v03.phase_feedback import Memory

        m = Memory()
        for i in range(200):
            x = m.value(2.0 + np.sin(i * np.pi / 50), 1.0, -1)
            if i > 80:
                self.assertAlmostEqual(x, 2.0, places=11)
        self.assertEqual(m.value(19.0, 0.1, 1), 19.0)
        self.assertEqual(len(m.data), 0)
        with self.assertRaises(ValueError):
            m.value(float("nan"), 1.0, 1)
