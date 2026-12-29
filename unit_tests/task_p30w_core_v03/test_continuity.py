import unittest
import numpy as np
from core_v03.controller import Controller as Prior, TURNS, DT
from test_control03 import roll

ZERO = (0.0, 0.0, 0.0)


def yaw(z):
    return (0.0, 0.0, z)


class Continuity(unittest.TestCase):
    def make(self):
        from core_v03.continuous import Controller

        return Controller()

    def test_free_running_clock(self):
        for a, b, ticks in [(1, 1, 38), (1, -1, 32), (-1, 1, 48), (-1, -1, 25)]:
            c = self.make()
            roll(c, yaw(a * 0.8), 41)
            roll(c, ZERO, ticks)
            self.assertFalse(c.blend)
            roll(c, yaw(b * 0.03), 1)
            wanted = (
                (41 + ticks) * DT * TURNS[a][0] + (a != b) * 0.5 + DT * TURNS[b][0]
            ) % 1
            self.assertAlmostEqual(c.elapsed, wanted, places=12)
            self.assertEqual(c.origin, b)

    def test_zero_emits_no_new_targets(self):
        c, prev = self.make(), Prior()
        for command, n in [(yaw(0.7), 67), (ZERO, 100)]:
            np.testing.assert_array_equal(roll(c, command, n), roll(prev, command, n))
        self.assertGreater(c.elapsed, 0.0)
        self.assertEqual(c.origin, 0)

    def test_reset(self):
        for cmd, mode in [(ZERO, "stand"), (ZERO, "sit"), ((0.2, 0.0, 0.0), "walk")]:
            c = self.make()
            roll(c, yaw(1.0), 74)
            roll(c, ZERO, 35)
            roll(c, cmd, 1, mode)
            self.assertEqual(c.direction, 0)
            roll(c, ZERO, 16, "stand")
            roll(c, yaw(-0.01), 1)
            self.assertAlmostEqual(c.angle, DT * TURNS[-1][0])
            c.reset()
            self.assertEqual(c.direction, 0)
            self.assertEqual(c.elapsed, 0)

    def test_rejected_observation_not_a_tick(self):
        c = self.make()
        roll(c, yaw(1.0), 45)
        roll(c, ZERO, 37)
        before = c.direction, c.elapsed, c.origin, c.angle, c.phase
        with self.assertRaises(ValueError):
            roll(c, yaw(-2.0), 1)
        self.assertEqual((c.direction, c.elapsed, c.origin, c.angle, c.phase), before)
        with self.assertRaises(ValueError):
            roll(c, yaw(-0.2), 1, "stand")
        self.assertEqual((c.direction, c.elapsed, c.origin, c.angle, c.phase), before)

    def test_no_reset_on_direct_change(self):
        c, prev = self.make(), Prior()
        for cmd in [yaw(0.9), yaw(-0.9), (0.14, 0.0, -0.9), ZERO]:
            np.testing.assert_array_equal(roll(c, cmd, 64), roll(prev, cmd, 64))

    def test_restarts_match_first_cycle_and_limit_change_of_phase(self):
        for sign in (-1, 1):
            p, c = Prior(), self.make()
            for cmd, n in [(yaw(-sign * 1.3), 150), (ZERO, 35), (yaw(sign * 1.3), 22)]:
                np.testing.assert_array_equal(roll(c, cmd, n), roll(p, cmd, n))
            f = TURNS[sign][0]
            for _ in range(240):
                last = c.angle
                roll(c, yaw(sign * 1.3), 1)
                rate = ((c.angle - last) % 1) / DT
                self.assertLessEqual(abs(rate - f), f - 1.9 + 1e-10)
            self.assertAlmostEqual(c.angle, c.elapsed, places=11)


class ReferenceGuard(unittest.TestCase):
    def test_project_only_spring_reference(self):
        from core_v03.continuous import project_calf

        pos = np.repeat(-1.5, 4)
        speed = np.array([-0.65, 0.65, -0.9, 0.9])
        block = np.zeros((4, 6))
        block[:, 0] = pos + np.array([0.13, -0.13, -0.04, 0.04])
        block[:, 3:] = (700, 17, 110)
        original = block.copy()
        expected = project_calf(block, pos, speed)
        np.testing.assert_array_equal(original, block)
        np.testing.assert_array_equal(expected[2:], block[2:, 0])
        self.assertTrue(np.all(abs(expected[:2] - pos[:2]) < 0.13))
        for t in [0.0, 0.002, 0.022]:
            demand = 700 * (expected - pos - speed * t) - 17 * speed
            self.assertLessEqual(abs(demand).max(), 100 + 1e-8)
        self.assertLessEqual(abs(700 * (expected - pos)).max(), 100 + 1e-8)

    def test_failed_case_29(self):
        from pauses import test, PARAM
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as folder:
            r = test((Path(folder), "new", 29, PARAM[29]))
        self.assertTrue(r["ok"], r)
