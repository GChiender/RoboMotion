import unittest
from release_bound import limit, setup, NAME, activate

ONE = ("all_4ms", (-1, 0.7, 1.3, 152, 1, 36))
import queue_suite as run
from guard_review import detail
from review import BASE
from joint_guard import data


class Advance(unittest.TestCase):
    def test_reserve(self):
        for s in (-1, 1):
            q = lambda left, v, h: limit(s, left * s, v * s, h * s)
            self.assertTrue(q(0.021, 0.398, 0.0096))
            self.assertFalse(q(0.019, 0.398, 0.0096))
            self.assertFalse(q(0.021, 0.398, -0.0096))
            self.assertFalse(q(0.021, -0.398, 0.0096))
            self.assertFalse(q(0.021, 0.15, 0.0096))
            self.assertFalse(q(0.021, float("nan"), 0.0096))

    def test_paired_tail(self):
        old = detail(data(BASE / "sustained_stress"))[ONE]
        with activate():
            a = run.step((NAME, *ONE))
        self.assertEqual(a["prior_sha"], old["prior_sha"])
        self.assertFalse(a["extended_failed"])
        self.assertEqual(a["area_veto"], 1)
        self.assertEqual(a["held_tick"], 1)
        self.assertAlmostEqual(a["active_s"], float(old["active_s"]) + 0.02)
        self.assertGreater(abs(float(old["late_error"])), 2)
        self.assertLess(abs(a["late_error"]), 2)


class Interruption(unittest.TestCase):
    def drive(self, tick, reason, sign=1):
        import numpy as np
        from types import SimpleNamespace
        from release_bound import Reserved

        g = np.array([0.0, 0.0, -1.0])
        w = np.array([0.0, 0.0, 0.3 * sign])
        device = SimpleNamespace(prior=None, hip_forecast=-0.005 * sign)
        p = Reserved(0.32 * sign, 30, 1, 20, 1, device)
        for t in range(tick):
            z = p.next(t, w, g)
            if t == 52:
                self.assertEqual(z, 0.18 * sign)
            if t == tick - 1 and reason == "invalid":
                continue
            for i in (0, 10, 20, 30):
                p.sample(40 * t + i, w, g)
        if reason == "timeout":
            p.plan.timeout = p.plan.ticks
        s = p.next(tick + int(reason == "missing"), w, g, reason == "cancelled")
        self.assertEqual(s, 0.0)
        self.assertEqual(p.status, reason)
        if tick == 52:
            self.assertIsNone(p.held)
        else:
            self.assertEqual(p.held, 52)
        for i in range(tick + 1, tick + 6):
            self.assertEqual(p.next(i, w, g), 0.0)
            self.assertEqual(p.status, reason)

    def test_fault_at_either_boundary(self):
        for sign in (-1, 1):
            for tick in (52, 53):
                for reason in ("cancelled", "invalid", "missing", "timeout"):
                    with self.subTest(sign=sign, tick=tick, reason=reason):
                        self.drive(tick, reason, sign)
            self.drive(53, "released", sign)
