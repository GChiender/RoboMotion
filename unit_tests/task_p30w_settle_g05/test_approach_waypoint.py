import unittest
from math import nan, inf
from itertools import product
import numpy as np
from core_v03.controller import DT, LOW
from angle_control import Approach
from reverse import brake_arc, SLEW
from approach_waypoint import (
    inverse,
    preview,
    Valve,
    Arrival,
    trial,
    grid,
    sample,
    summary,
    eligible,
)


class ApproachPoint(unittest.TestCase):
    def test_exact_discrete_slew(self):
        for x in [0.0, *np.linspace(0.01, 0.8, 401)]:
            b = x * DT + brake_arc(x)
            self.assertAlmostEqual(inverse(b), x, 12)
        self.assertAlmostEqual(inverse(50), Approach.ceiling, 12)
        self.assertEqual(preview("ramp", 0.0001, 0, 0.18), LOW)
        self.assertAlmostEqual(preview("ramp", 0.8, 0, 0.18), LOW + 0.1)
        self.assertAlmostEqual(preview("horizon", 0.080, -0.7, 0.5), 0.5)
        for v in (-0.1, nan, inf):
            with self.assertRaises(ValueError):
                inverse(v)
        for name, u in [("unknown", 0.0), ("horizon", nan), ("ramp", inf)]:
            with self.assertRaises(ValueError):
                preview(name, 0.1, u, 0.4)

    def test_abort(self):
        for reason in ("cancelled", "missing", "invalid"):
            c = Valve()
            a = Arrival(1.3, 150, 1, 31, -1, c)
            w = np.zeros(3)
            g = np.array([0.0, 0.0, -1.0])
            self.assertEqual(a.next(0, w, g), 1.3)
            self.assertIsNotNone(c.entry)
            self.assertEqual(
                a.next(
                    2 if reason == "missing" else 1,
                    w * np.nan if reason == "invalid" else w,
                    g,
                    reason == "cancelled",
                ),
                0,
            )
            self.assertIsNone(c.entry)
            self.assertEqual(a.status, reason)
            self.assertEqual(a.next(2, w, g), 0)

    def test_four_turns_no_backdating(self):
        for direction, z in product([-1, 1], ["horizon", "ramp"]):
            k = (-1, 0.7, direction * 1.3, 150, 20, 50)
            d, r = trial((z, ("nominal", k)))
            self.assertEqual(r["status"], "released")
            self.assertGreater(r["approach_steps"], 0)
            n = int(d["waypoint"])
            self.assertTrue((d["request"][:n] == k[2]).all())
            self.assertEqual(list(d["reference"][n : n + 20]), [0] * 20)
            self.assertEqual(len(d["request"]) - int(d["off"]), 500)
            self.assertFalse(d["request"][-500:].any())
            self.assertTrue(np.all(d["reference"][:n] * direction >= LOW - 1e-9))
            self.assertLess(abs(r["first_error"]), 2.0)

    def test_design_and_decision(self):
        self.assertEqual(len(grid()), 5120)
        self.assertGreater(len(sample()), 226)
        old = dict(fails=0, worst=1.8, pass1=3, gap=1.0, relative=1.0)
        new = dict(old, relative=0.6, gap=0.6)
        self.assertTrue(eligible(old, new))
        for field, value in dict(
            fails=1, worst=1.81, pass1=2, gap=1.0, relative=1.0
        ).items():
            self.assertFalse(eligible(old, dict(new, **{field: value})))
