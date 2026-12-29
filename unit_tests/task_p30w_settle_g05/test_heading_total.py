import unittest
import numpy as np
from heading_total import Route, residual, turn, programs
from settled_spin import Settled


class HeadingTests(unittest.TestCase):
    def test_yaw_is_not_wrapped_or_restarted_at_gap(self):
        self.assertAlmostEqual(residual(12.4, 3.0, 12.6), 2.8)
        self.assertAlmostEqual(residual(-12.4, 3.0, -12.6), 3.2)
        for args in [
            (1.0, 0.1, 1.2),
            (1.0, 0.1, 1.1),
            (1.0, 0.0, 1.0),
            (1.0, float("nan"), 0.0),
        ]:
            with self.assertRaises(ValueError):
                residual(*args)

    def test_expired_and_invalid_packets_latch_at_zero(self):
        o = np.array([0.0, 0.0, 1.0])
        g = np.array([0.0, 0.0, -1.0])
        for invalid, args in [
            ("missing", (2, o, g)),
            ("missing", (0, o, g)),
            ("invalid", (1, np.array([0.0, 0.0, float("inf")]), g)),
            ("invalid", (1, o, -g)),
            ("cancelled", (1, o, g, True)),
        ]:
            r = Route(1.3, 150, 2, 150, 1, Settled())
            self.assertEqual(r.next(0, o, g), 1.3)
            self.assertEqual(r.next(*args), 0.0)
            self.assertEqual(r.status, invalid)
            self.assertEqual(r.next(2, o, g), 0.0)
        r = Route(-1.3, 10, 2, 10, 1, Settled())
        for i in range(42):
            r.next(i, o * 0, g)
        self.assertEqual(r.status, "timeout")

    def test_new_conditions_are_disjoint(self):
        self.assertEqual(len(programs("same")), 7176)
        self.assertEqual(len(set(programs("new"))), 640)
        self.assertFalse(
            set(programs("same") + programs("reverse")) & set(programs("new"))
        )

    def test_total_not_equal_relative(self):
        for s, mu, r, n, g, m in [
            (1, 0.9, -1.3, 150, 20, 150),
            (-1, 0.9, -1.3, 150, 1, 50),
        ]:
            d = turn((s, mu, r, n, g, m))
            self.assertEqual((d["status"], d["failed"]), ("released", 0))
            self.assertAlmostEqual(d["target_deg"], np.degrees(0.02 * r * (n + s * m)))
            self.assertAlmostEqual(
                d["error"], d["first_error"] + d["gap_turn"] + d["relative_error"]
            )
            self.assertLessEqual(max(abs(d["error"]), abs(d["short_error"])), 2)
            if s == 1:
                self.assertGreater(abs(d["relative_error"]), 2.0)


class BrakeLimits(unittest.TestCase):
    def test_new_endpoint_projection(self):
        from net_limit import CASE

        old = turn(CASE, controller=Settled)
        self.assertEqual((old["failed"], old["clips"]), (1, 2))
        fixed = turn(CASE)
        self.assertEqual((fixed["failed"], fixed["clips"]), (0, 0))
        self.assertEqual(old["prior_sha"], fixed["prior_sha"])
        self.assertGreater(fixed["pitch_projections"], 0)
        self.assertLessEqual(abs(fixed["error"]), 2.0)
