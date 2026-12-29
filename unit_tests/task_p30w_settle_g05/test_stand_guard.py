import unittest
from stand_guard import simulate, problems, inspect_tail, run, row, initial
from rebound import SLOW, RIGHT, LIMIT
from review import BASE, rows, load_trace
from guard_review import ident
from heading_repeat import verify_row
from audit_transients import CRITICAL
import numpy as np


class Terminal(unittest.TestCase):
    def test_earlier_known_slow_run_and_timing(self):
        d = load_trace(BASE / "late_quiet/local.npz")
        with self.assertRaises(ValueError):
            inspect_tail(d, 0.0)
        a = load_trace(BASE / "local_traces/right_hip_late.npz")
        target = float(
            next(
                x
                for x in rows(BASE / "local_traces/cases.csv")
                if x["name"] == "right" and x["label"] == "hip_late"
            )["target_deg"]
        )
        q = inspect_tail(a, target)
        self.assertGreater(q["late_error"], 2.0)
        self.assertEqual(q["late_still"], 1)
        b = {**a, "request": a["request"].copy()}
        b["request"][-1] = 0.1
        with self.assertRaises(ValueError):
            inspect_tail(b, target)

    def test_precise_baseline_and_extended_flags(self):
        a = simulate(("bound", "all_4ms", SLOW))
        ref = next(
            r
            for r in rows(BASE / "rebound.csv")
            if ident(r) == ("all_4ms", SLOW) and r["version"] == "bound"
        )
        self.assertEqual(a["initial_mit"], ref["initial_mit"])
        self.assertEqual(a["mit_hash"], ref["mit_hash"])
        self.assertAlmostEqual(a["late_error"], float(ref["err10"]))
        x = {k: str(v) for k, v in a.items()}
        self.assertEqual(problems(x), [])
        self.assertEqual(
            problems(dict(x, late_wz="1.31", extended_failed="1")), ["late_wz"]
        )
        with self.assertRaises(ValueError):
            problems(dict(x, late_error="2.1"))
        with self.assertRaises(ValueError):
            problems(dict(x, late_v="nan"))
        with self.assertRaises(ValueError):
            problems(dict(x, late_v="0.04"))

    def test_do_not_substitute_other_controllers(self):
        with self.assertRaises(ValueError):
            run(("train", "nominal", SLOW))
