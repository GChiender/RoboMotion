import unittest
import numpy as np
import signals as s


class Signals(unittest.TestCase):
    def test_A1_clock(self):
        t = np.arange(410) * 0.02
        y = np.cos(2 * np.pi * 2.124 * t[:, None] + np.pi * np.arange(12)) + 0.21
        self.assertAlmostEqual(s.dominant(t, y), 2.124, delta=0.002)
        for bad in [np.ones_like(y), y[:, :11], y * np.nan]:
            with self.assertRaises(ValueError):
                s.dominant(t, bad)

    def test_A2_pd(self):
        obs = np.zeros((2, 12))
        vel = obs + 0.5
        target = np.zeros((2, 12, 6))
        target[:, :, :] = [0.2, 0.1, 2, 80, 9, 110]
        u = s.equivalent(target, obs, vel)
        self.assertIsNotNone(u)
        tau = 80 * 0.2 + 9 * (0.1 - 0.5) + 2
        np.testing.assert_allclose(415 * u[:, :4] - 30 * 0.5, tau)
        np.testing.assert_allclose(700 * u[:, 4:] - 17 * 0.5, tau)

    def test_A3_storage(self):
        d = s.recording("first")
        self.assertIsNotNone(d)
        self.assertEqual(d["state"].shape, (1142, 16, 8))
        s.check(d)
        d["axis_names"][[1, 2]] = d["axis_names"][[2, 1]]
        with self.assertRaises(ValueError):
            s.check(d)
        d = s.recording("first")
        d["board_ns"][2] += 1
        with self.assertRaises(ValueError):
            s.check(d)
        with self.assertRaises(ValueError):
            s.recording("unknown")

    def test_A4_pair(self):
        d = s.recording("first")
        if d is None:
            self.fail("absent")
        v = s.reference("first")
        m = s.scores(d, v)
        self.assertEqual(len(m), 2)
        self.assertAlmostEqual(m[0]["wheel_worst"], 3.877, places=3)
        self.assertLess(m[0]["cmd_mean"][14], -4.0)
        self.assertGreater(m[0]["actual_cmd_mean"][14], 0.0)
        v["command"][100, 0] += 0.1
        with self.assertRaises(ValueError):
            s.scores(d, v)

    def test_A5_relative_phase(self):
        t = np.arange(400) * 0.02
        phase = np.arange(12) * 0.3

        def signal(phi):
            return np.cos(2 * np.pi * 2 * t[:, None] + phase + phi)

        a = s.phase_delta(t, signal(0), signal(3 * np.pi / 2), 2.0, 2.0)
        self.assertIsNotNone(a)
        self.assertAlmostEqual(a["relative_deg"], 0.0)
        self.assertAlmostEqual(a["absolute_deg"], 90.0)
        b = s.phase_delta(t, signal(0), signal(np.r_[np.pi, np.zeros(11)]), 2.0, 2.0)
        self.assertAlmostEqual(b["relative_deg"], 180 * 11 / 66)
        self.assertAlmostEqual(b["absolute_deg"], 15.0)
