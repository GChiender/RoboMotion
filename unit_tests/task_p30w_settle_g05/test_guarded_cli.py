import unittest, contextlib, io, json
from offline_turn import parse, evaluate, render
from review import BASE, rows
from guard_review import ident
from rebound import SLOW
from joint_guard import data


class GuardedRecheck(unittest.TestCase):
    def test_optional_offline_path(self):
        args = parse(["--example", "peak", "--guarded"])
        self.assertEqual(args.delay, "all_4ms")
        self.assertEqual(parse(["--example", "settle"]).delay, "all_4ms")
        self.assertEqual(parse(["--example", "drift"]).delay, "hip_late")
        self.assertEqual(parse(["--example", "touch"]).delay, "nominal")
        self.assertEqual(
            parse(["--example", "peak", "--delay", "nominal"]).delay, "nominal"
        )
        self.assertTrue(args.tail10)
        self.assertFalse(parse(["--example", "reverse20"]).guarded)
        for cmd in (
            "--angle 60 --guarded",
            "--roundtrip 20 --tail10",
            "--example settle --hz 50 --guarded",
            "--example peak --tail10 --hz 50",
        ):
            with (
                self.subTest(cmd=cmd),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(cmd.split())

    def test_both_versions_keep_correct_outcome(self):
        s, _ = evaluate(parse(["--example", "peak", "--tail10"]))
        self.assertFalse(s["all_pass"])
        self.assertAlmostEqual(s["records"][0]["metrics"]["cycle_psi_dot"], 1.311047, 5)
        self.assertIn("超过", render(s))
        info, d = evaluate(parse(["--example", "settle", "--guarded"]))
        self.assertTrue(info["all_pass"])
        self.assertFalse(info["training"] or info["hardware"])
        r = info["records"][0]["metrics"]
        ref = next(
            x
            for x in data(BASE / "clock_focus")
            if ident(x) == ("all_4ms", SLOW) and x["version"] == "clock"
        )
        self.assertEqual(ref["mit_hash"], r["mit_hash"])
        self.assertAlmostEqual(float(ref["late_error"]), r["late_error"])
        self.assertEqual(ref["final_mit"], r["final_mit"])
        self.assertEqual(info["brake_rule"], "clock")
        self.assertEqual(len(d[0]["request"]) - int(d[0]["off"]), 500)
        self.assertIn("10 s", render(info))
        self.assertIn("制动修正", render(info))
