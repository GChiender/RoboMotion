import unittest, contextlib, io
from offline_turn import parse, evaluate, render
from guard_review import detail
from review import BASE, rows
from interior import CASES


class Terminal(unittest.TestCase):
    def test_offline_bounds(self):
        for text in (
            "--angle 20 --sustained",
            "--roundtrip 45 --sustained",
            "--example midturn --refined --sustained",
            "--example midturn --sustained --hz 50",
            "--example rebound --sustained --train",
        ):
            with (
                self.subTest(text=text),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(text.split())

    def test_preview_and_fallback(self):
        args = parse("--example midturn --sustained".split())
        s, d = evaluate(args)
        ref = detail(
            [r for r in rows(BASE / "interior.csv") if r["version"] == "midpoint"]
        )["all_4ms", CASES[2]]
        self.assertEqual(s["records"][0]["metrics"]["final_mit"], ref["final_mit"])
        self.assertEqual(s["brake_rule"], "sustained")
        self.assertTrue(s["all_pass"])
        self.assertGreater(s["interior_steps"], 0)
        self.assertIn("中段", render(s))
        a, d = evaluate(parse("--example rebound --sustained".split()))
        self.assertEqual(a["delay"], "thigh_late")
        self.assertEqual(a["extra_ticks"], 0)
        self.assertTrue(a["all_pass"])
        self.assertFalse(d[0]["request"][-500:].any())
