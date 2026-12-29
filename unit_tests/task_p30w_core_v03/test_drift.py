import unittest
import numpy as np
from core_v01.controller import Q_STAND, WHEEL_RADIUS
from core_v03.controller import Controller
from test_control03 import roll
from signals import reference


class Drift(unittest.TestCase):
    def test_C1_level(self):
        from core_v03.odometry import rolling

        # The only motion is wheel roll at 1 m/s.
        v = np.zeros(16)
        v[12:] = 1.0 / WHEEL_RADIUS
        a = rolling(np.zeros(3), np.array([0.0, 0.0, -1.0]), Q_STAND, v)
        np.testing.assert_allclose(a, [1.0, 0.0], atol=1e-12)
        b = rolling(np.zeros(3), np.array([0.0, 0.0, -1.0]), Q_STAND, -v)
        np.testing.assert_allclose(b, -a, atol=1e-12)

    def test_C2_reference(self):
        from core_v03.odometry import rolling
        from rolling import contacts

        obs = reference("first")["observation"][::7]
        est, h = contacts(obs)
        ref = np.c_[est[np.arange(len(h)), h.argmax(1), 0], np.median(est[:, :, 1], 1)]
        got = [rolling(r[:3], r[3:6], r[6:22], r[22:]) for r in obs]
        np.testing.assert_allclose(got, ref, atol=2e-12)

    def test_C3_off(self):
        ctl = Controller()
        roll(ctl, (0.0, 0.0, 0.36), 100)
        roll(ctl, (0.0, 0.0, 0.0), 100, "stand")
        np.testing.assert_array_equal(ctl.drift, np.zeros(2))

    def test_C4_handoff(self):
        from core_v01.__main__ import simulate

        for w, end in ((1.3, (0.4, 0.0, 1.3)), (-1.3, (0.0, 0.16, 0.0))):
            steps = (
                [("hold", "stand", (0.0, 0.0, 0.0))] * 65
                + [("spin", "walk", (0.0, 0.0, w))] * 150
                + [("handoff", "walk", end)] * 150
                + [("brake", "stand", (0.0, 0.0, 0.0))] * 75
            )
            ctl = Controller()
            v = simulate(steps, {}, controller=ctl)
            with self.subTest(w=w):
                self.assertEqual(v["saturation"][-1].sum(), 0)
                self.assertGreater(ctl.shaped_positions.sum(), 0)
                self.assertTrue(np.all(v["mit"][:, :12, 5] == 110.0))

    def test_C5_equal_height_does_not_pick_one_side(self):
        from core_v03.odometry import rolling

        for yaw in (-1.3, 1.3):
            est = rolling([0, 0, yaw], [0, 0, -1], Q_STAND, np.zeros(16))
            self.assertAlmostEqual(est[0], 0.0, places=12)
