"""Offline engineering screens, thresholds do not authorize equipment."""

import unittest
import numpy as np
from core_v01.world import World
from core_v01.controller import Controller, Q_STAND


def pose(w):
    u, x, y, z = w.data.qpos[3:7]
    return np.r_[
        w.data.qpos[:3], np.arctan2(2 * (u * z + x * y), 1 - 2 * (y * y + z * z))
    ]


def move(w, n, cmd=(0, 0, 0), mode="walk"):
    for _ in range(n):
        w.step(cmd, mode)
    return pose(w)


class Motion(unittest.TestCase):
    def test_sit_rise(self):
        w = World()
        start = move(w, 60)
        self.assertGreater(start[2], 0.45)
        sit = move(w, 390, mode="sit")
        self.assertLess(sit[2], 0.20)
        stand = move(w, 510, mode="stand")
        self.assertLess(abs(stand[2] - start[2]), 0.025)
        self.assertLess(np.linalg.norm(w.data.qvel[:3]), 0.03)

    def test_maneuvers(self):
        for name, cmd, k, sign in [
            ("forward", [0.4, 0, 0], 0, 1),
            ("back", [-0.4, 0, 0], 0, -1),
            ("left", [0, 0.16, 0], 1, 1),
            ("right", [0, -0.16, 0], 1, -1),
            ("ccw", [0, 0, 0.36], 3, 1),
            ("cw", [0, 0, -0.36], 3, -1),
            ("curve", [0.4, 0, 0.36], 3, 1),
            ("reverse_curve", [0.4, 0, -0.36], 3, -1),
        ]:
            with self.subTest(case=name):
                w = World()
                start = move(w, 65)
                mid = move(w, 150, cmd)
                end = move(w, 75)
                disp = end - start
                self.assertGreater(disp[k] * sign, 0.15 if k == 1 else 0.38, disp)
                if k == 1:
                    self.assertLess(abs(disp[0]), 0.12)
                if k == 3 and cmd[0]:
                    self.assertGreater(disp[0], 0.4)
                self.assertGreater(min(mid[2], end[2]), 0.40)
                self.assertLess(np.linalg.norm(w.data.qvel[:6]), 0.04)

    def test_reject(self):
        c = Controller()
        for cmd, mode in (
            ([0, 0, np.nan], "walk"),
            ([0, 0, 1], "sit"),
            ([0] * 3, "bogus"),
        ):
            with self.assertRaises(ValueError):
                c.step([0] * 3, [0, 0, -1], Q_STAND, np.zeros(16), cmd, mode)


class MotionGuard(unittest.TestCase):
    def test_no_tuck_while_spinning(self):
        c = Controller()
        for i in range(50):
            c.step(
                [0, 0, 0.2], [0, 0, -1], Q_STAND, np.zeros(16), [0.0] * 3, mode="sit"
            )
        self.assertEqual(c.fold, 0.0)

    def test_reject_unstable_and_bad_target(self):
        c = Controller()
        with self.assertRaises(ValueError):
            c.step([0.0] * 3, [1, 0, 0], Q_STAND, np.zeros(16), [0.0] * 3)

        class Broken(Controller):
            def step(self, *args, **kwargs):
                t = super().step(*args, **kwargs)
                t[2, 0] = 20.0
                return t

        with self.assertRaises(ValueError):
            World(controller=Broken()).step([0] * 3)


class ObservedBoundaries(unittest.TestCase):
    def test_fold_freezes_on_new_spin(self):
        c = Controller()
        for i in range(12):
            c.step([0] * 3, [0, 0, -1], Q_STAND, np.zeros(16), [0.0] * 3, mode="sit")
        first = c.fold
        self.assertGreater(first, 0.0)
        for i in range(50):
            c.step(
                [0, 0, 0.2], [0, 0, -1], Q_STAND, np.zeros(16), [0.0] * 3, mode="sit"
            )
        self.assertEqual(c.fold, first)

    def test_a1_cadence(self):
        c = Controller()
        c.fold = 1.0
        for i in range(450):
            c.step([0] * 3, [0, 0, -1], Q_STAND, np.zeros(16), [0.0] * 3, mode="stand")
            if i == 100:
                self.assertGreater(c.fold, 0.95)
            if i == 220:
                self.assertGreater(c.fold, 0.5)
        self.assertAlmostEqual(c.fold, 0.0)
        for i in range(339):
            c.step([0] * 3, [0, 0, -1], Q_STAND, np.zeros(16), [0.0] * 3, mode="sit")
            if i == 160:
                self.assertLess(c.fold, 0.55)
        self.assertAlmostEqual(c.fold, 1.0)

    def test_creep(self):
        for speed in (0.01, -0.01, 0.03, -0.03):
            with self.subTest(speed=speed):
                w = World()
                a = move(w, 65)
                move(w, 150, [0, speed, 0])
                d = move(w, 75) - a
                self.assertGreater(d[1] * np.sign(speed), abs(d[0]), d)
                self.assertGreater(d[1] * np.sign(speed), 0.4 * abs(speed) * 3, d)

    def test_wheel_envelope(self):
        c = Controller()
        for i in range(65):
            m = c.step([0] * 3, [0, 0, -1], Q_STAND, np.zeros(16), [1.0, 0.0, 1.3])
            self.assertLessEqual(max(abs(m[12:, 1])), 15.0)
