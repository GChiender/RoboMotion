import unittest
from core_v03 import idle
from core_v01.controller import Q_STAND
import numpy as np
from phase_support import Candidate

ZERO = (0.0, 0.0, 0.0)


def tick(c, v, gyro=0.0, mode="walk"):
    return c.step(
        (0.0, 0.0, gyro), (0.0, 0.0, -1.0), Q_STAND, np.zeros(16), (0.0, 0.0, v), mode
    )


class Timing(unittest.TestCase):
    def test_rest_frees_support(self):
        c = Candidate(phase=True)
        for _ in range(34):
            tick(c, 1.3)
        for _ in range(90):
            tick(c, 0.0)
            if c.quiet_frames == 9:
                break
        self.assertEqual(c.quiet_frames, 9)
        self.assertEqual(c.direction, 1)
        tick(c, 0.0)
        self.assertEqual(c.direction, 0, "settled gait clock must expire")

    def test_transfer_on_stance(self):
        c = Candidate(phase="stance", guard=True)
        for _ in range(34):
            tick(c, 1.3)
        for _ in range(70):
            tick(c, 0.0, 0.10)
            if not c.blend:
                break
        self.assertEqual(c.quiet_frames, 0)
        self.assertEqual(c.direction, 0, "no dormant phase after support transfer")

    def test_no_quiet_without_observation(self):
        c = Candidate(phase=True, guard=True)
        for _ in range(34):
            tick(c, -1.3)
        for _ in range(68):
            tick(c, 0.0, 0.08)
        self.assertEqual(c.direction, -1)
        self.assertEqual(c.early_expiry, 0)

    def test_release_clears_once(self):
        c = Candidate(phase=True, guard=True)
        for v in [1.3] * 34 + [0.0] * 90:
            tick(c, v)
        self.assertEqual(c.early_expiry, 1)
        for _ in range(26):
            tick(c, -1.3)
        self.assertTrue(c.guarding)
        self.assertEqual(c.offset, 0.0)
        c.reset()
        self.assertEqual(
            (c.early_expiry, c.guarding, c.track_settle), (0, False, False)
        )

    def test_reference_identity(self):
        a, b = idle.Controller(), Candidate()
        for v in (
            [0.18] * 60
            + [0.0] * 40
            + [1.3] * 40
            + list(np.linspace(1.3, 0, 16))
            + [0.0] * 80
        ):
            np.testing.assert_array_equal(tick(a, v), tick(b, v))

    def test_brake_boundary(self):
        from phase_support import CONFIG

        for sign in [-1, 1]:
            for name, expected in [("base", 0.0), ("tail", 1.0), ("carrier", 1.0)]:
                c = Candidate(**CONFIG[name])
                for v in [0.36] * 35 + [
                    np.nextafter(0.36, 1.0),
                    0.32,
                    0.23,
                    0.14,
                    0.05,
                    0.0,
                ]:
                    tick(c, v * sign)
                self.assertAlmostEqual(c.scale, expected)

    def test_protection_retained(self):
        from phase_support import CONFIG

        for name in CONFIG:
            c = Candidate(**CONFIG[name])
            with self.assertRaisesRegex(ValueError, "invalid mode or request"):
                c.step((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), Q_STAND, np.zeros(16), ZERO)
            with self.assertRaisesRegex(ValueError, "invalid mode or request"):
                tick(c, 1.31)
            self.assertTrue(np.isfinite(tick(c, 0.0)).all())

    def test_translation_unchanged_from_rest(self):
        from phase_support import CONFIG

        for name in ["tail", "carrier"]:
            a, b = idle.Controller(), Candidate(**CONFIG[name])
            for cmd in [(0.25, 0.0, 0.36)] * 30 + [(0.0, 0.0, 0.0)] * 32:
                args = ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), Q_STAND, np.zeros(16), cmd)
                np.testing.assert_array_equal(a.step(*args), b.step(*args))

    def test_independent_cadence(self):
        from phase_support import CONFIG
        from core_v03.controller import TURNS, DT

        for sign in [-1, 1]:
            c = Candidate(**CONFIG["carrier"])
            for _ in range(15):
                tick(c, sign * 0.18)
            self.assertAlmostEqual(c.slow_angle, 15 * DT * TURNS[sign][0])
            self.assertEqual(c.velocity[2], sign * 0.18)
