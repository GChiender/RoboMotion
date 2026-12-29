import unittest
import numpy as np
from core_v01.controller import Q_STAND
from core_v02.controller import Controller as Prior
from core_v03.controller import Controller
from core_v01.__main__ import simulate
from core_v01.real import observed_initial
from signals import recording, reference, summarize


def roll(act, cmd, n, mode="walk"):
    return np.stack(
        [
            act.step(
                np.array([0.0, 0.0, cmd[2]]),
                np.array([0.0, 0.0, -1.0]),
                Q_STAND,
                np.zeros(16),
                cmd,
                mode,
            )
            for i in range(n)
        ]
    )


class Step(unittest.TestCase):
    def test_B1_compatible(self):
        for cmd, mode in [
            ((0.0, 0.0, 0.0), "stand"),
            ((0.0, 0.0, 0.0), "sit"),
            ((0.0, 0.16, 0.0), "walk"),
            ((1.0, 0.0, 0.0), "walk"),
        ]:
            np.testing.assert_array_equal(
                roll(Controller(), cmd, 100, mode), roll(Prior(), cmd, 100, mode)
            )
        for cmd in ((1.1, 0, 0), (0, 0, 1.4), (0, np.nan, 0)):
            with self.assertRaises(ValueError):
                roll(Controller(), cmd, 1)

    def test_B2_inner_rear(self):
        cmd = (0.0, 0.0, 1.3)
        v = Controller()
        a = roll(v, cmd, 450)
        self.assertGreater(a[50:, 14, 1].mean(), 0.0)
        self.assertLess(a[50:, 12, 1].mean(), 0.0)
        self.assertLessEqual(np.max(np.abs(a[:, 12:, 1])), 15.0)
        v.reset()
        np.testing.assert_array_equal(a, roll(v, cmd, 450))

    def test_B2_off(self):
        v = Controller()
        roll(v, (0.0, 0.0, 1.3), 100)
        z = roll(v, (0.0, 0.0, 0.0), 75, "stand")
        np.testing.assert_array_equal(
            z[-1], roll(Prior(), (0.0, 0.0, 0.0), 1, "stand")[0]
        )


class Spin(unittest.TestCase):
    def test_B3_development(self):
        d = recording("first")
        old = summarize(d, reference("first"))
        steps = [("fit", "walk", v) for v in d["u"]]
        x = simulate(steps, observed_initial(d), controller=Controller())
        new = summarize(d, x)
        for a, b in zip(old["windows"], new["windows"], strict=True):
            for m in ("hz_diff", "wheel_mae_mean", "wheel", "leg"):
                with self.subTest(metric=m):
                    self.assertLess(b[m], a[m])
            with self.subTest(phase=True):
                self.assertLess(b["phase"]["relative_deg"], a["phase"]["relative_deg"])
        self.assertEqual(new["clips"], 0)
        self.assertLess(new["end_speed"], 0.03)
        self.assertLess(new["end_rate"], 0.06)
