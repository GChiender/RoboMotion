from last_hold import keep, Candidate, simulate
from guard_review import ident
from turning_back import CASES
from review import BASE, rows
from types import SimpleNamespace
import unittest
import numpy as np


class SingleTick(unittest.TestCase):
    def test_symmetric(self):
        for s in (-1, 1):
            self.assertTrue(keep(s, s * 0.009, s * 0.33, -s * 0.006))
            for left, rate, h in (
                (0.009, 0.33, 0.006),
                (0.009, 0.33, 0),
                (0.001, 0.33, -0.009),
                (0.009, 0.17, -0.006),
                (0.009, -0.33, -0.006),
                (-0.009, 0.33, -0.006),
                (0.009, 0.33, float("nan")),
            ):
                self.assertFalse(keep(s, s * left, s * rate, s * h))

    def test_no_revive(self):
        for bad in ("cancelled", "missing", "invalid", "released", "timeout"):
            p = Candidate(0.9, 10, 1, 10, 1, SimpleNamespace())
            p.status = bad
            self.assertEqual(p.next(0, np.zeros(3), -np.eye(3)[2]), 0.0)
            self.assertEqual(p.status, bad)
            self.assertIsNone(p.off)
        p = Candidate(0.9, 10, 1, 10, 1, SimpleNamespace())
        self.assertEqual(p.next(0, np.zeros(3), -np.eye(3)[2], True), 0.0)
        self.assertEqual(p.status, "cancelled")

    def test_shift(self):
        k = "all_late", CASES[-1]
        a = simulate(k)
        ref = next(
            r for r in rows(BASE / "last_state" / "episodes.csv") if ident(r) == k
        )
        for f in ("target_deg", "prior_sha", "first_s", "gap_turn", "first_error"):
            self.assertEqual(str(a[f]), ref[f])
        self.assertAlmostEqual(a["active_s"], float(ref["active_s"]) + 0.02)
        self.assertEqual(a["late_clips"], 0)
