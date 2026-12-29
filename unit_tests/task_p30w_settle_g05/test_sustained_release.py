from sustained_release import Sustained, qualifies

TWO = ("thigh_late", (-1, 0.9, 1.3, 181, 20, 50))
from last_hold import simulate
from guard_review import detail
from joint_guard import data
from review import BASE
from core_v03.controller import LOW, DT
from turning_back import CASES
import numpy as np
from types import SimpleNamespace
import unittest


class Stored(unittest.TestCase):
    def test_pair(self):
        for s in (1, -1):
            f = -s * LOW * DT
            for v, expected in (
                (None, False),
                (np.nan, False),
                (-f, False),
                (f / 2, False),
                (f, True),
                (f * 2, True),
            ):
                self.assertEqual(qualifies(s, 0.009 * s, s * 0.33, f, v), expected)

    def test_never_revive(self):
        for state in ("invalid", "released", "cancelled", "missing", "timeout"):
            p = Sustained(0.9, 20, 1, 20, -1, SimpleNamespace())
            p.status = state
            self.assertEqual(p.next(0, np.zeros(3), -np.eye(3)[2]), 0.0)
            self.assertIsNone(p.held)
            self.assertEqual(p.status, state)

    def test_one_and_two(self):
        for job, should_hold in [(TWO, False), (("all_late", CASES[-1]), True)]:
            path = BASE / ("quantum_focus" if should_hold else "quantum_mirror")
            ref = detail(data(path))[job]
            r = simulate(job, Sustained, name="sustained")
            self.assertEqual(r["prior_sha"], ref["prior_sha"])
            self.assertEqual(r["target_deg"], float(ref["target_deg"]))
            self.assertEqual(r["final_mit"] == ref["final_mit"], should_hold)
            self.assertAlmostEqual(
                r["active_s"], float(ref["active_s"]) - (0 if should_hold else DT)
            )
            self.assertFalse(r["extended_failed"])
