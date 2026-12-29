import unittest
import numpy as np
from net_terminal import CASE
from heading_total import turn, programs
from net_candidate import TickRoute, stop_now, simulate, develop
from review import load_trace, ROOT
from settled_spin import Settled


class BetweenTicks(unittest.TestCase):
    def test_half_step_and_speed_guard(self):
        self.assertTrue(stop_now(0.18, 0.0018))
        self.assertFalse(stop_now(0.18, 0.0018001))
        self.assertFalse(stop_now(0.17, -0.1))
        self.assertFalse(stop_now(-0.18, -0.1))
        self.assertTrue(stop_now(0.45, -0.1))

    def test_unchanged_path_until_final_tick(self):
        a = turn(CASE)
        b = simulate(CASE)
        self.assertEqual(a["failed"], 1)
        self.assertEqual(b["failed"], 0)
        self.assertEqual(b["prior_sha"], a["prior_sha"])
        self.assertEqual(b["first_goal"], a["first_goal"])
        self.assertEqual(b["target_deg"], a["target_deg"])
        self.assertAlmostEqual(a["active_s"] - b["active_s"], 0.02)
        self.assertLess(abs(b["error"]), abs(a["error"]))
        self.assertAlmostEqual(b["error"], 1.541086, places=5)

    def test_latch(self):
        d = load_trace(ROOT / "net_one" / "Approach" / "-1_0.88_-1.3_181_1_15.npz")
        a = TickRoute(-1.3, 181, 1, 15, -1, Settled())
        for i in range(5):
            self.assertEqual(a.next(i, d["gyro"][i], d["down"][i]), -1.3)
        self.assertEqual(a.next(6, d["gyro"][6], d["down"][6]), 0.0)
        self.assertEqual(a.status, "missing")
        self.assertEqual(a.next(5, d["gyro"][5], d["down"][5]), 0.0)

    def test_fresh_sets_separate(self):
        before = set().union(
            *(set(develop(n)) for n in ("pilot", "same", "side", "reverse"))
        )
        self.assertFalse(before & set(programs("new")))
