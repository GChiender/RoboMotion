import unittest
from contextlib import redirect_stderr
from io import StringIO
from offline_turn import parse, evaluate, render
from motion_catalog import read_case


class Example(unittest.TestCase):
    def test_advance(self):
        prior, _ = evaluate(parse(["--example", "advance", "--sustained"]))
        new, _ = evaluate(parse(["--example", "advance", "--planned"]))
        self.assertEqual(new["mu"], 0.7)
        self.assertEqual(new["delay"], "all_4ms")
        self.assertFalse(prior["all_pass"])
        self.assertTrue(new["all_pass"])
        self.assertEqual(new["extra_ticks"], 1)
        self.assertEqual(new["brake_rule"], "fading")
        self.assertTrue(new["fading_hold"])
        self.assertIn("减弱", render(new))
        row = new["records"][0]["metrics"]
        self.assertEqual(row["prior_sha"], prior["records"][0]["metrics"]["prior_sha"])
        self.assertEqual(row["final_mit"], read_case("stress-00236")["final_mit"])
        self.assertLess(row["late_error"], 1.87)

    def test_planned_invalid(self):
        for arg in (
            "--angle 20",
            "--roundtrip 10",
            "--case focus-00001",
            "--example drift --mu .4",
            "--example touch --hz 50",
            "--example advance --sustained",
        ):
            with (
                self.subTest(arg=arg),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(arg.split() + ["--planned"])
