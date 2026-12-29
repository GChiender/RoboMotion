from offline_turn import parse, evaluate, render
from joint_guard import data
from review import BASE
from turning_back import CASES
from guard_review import detail
import unittest, io, contextlib


class LastCommand(unittest.TestCase):
    def test_no_implicit_switch(self):
        for s in (
            "--example spring --refined --guarded",
            "--example spring --refined --hz 50",
            "--angle 5 --refined",
            "--roundtrip -90 --refined",
            "--example spring --refined --train",
        ):
            with (
                self.subTest(s=s),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(s.split())

    def test_compared(self):
        for cmd, name, n, ok in (
            ("--guarded", "clock", 0, False),
            ("--refined", "quantum", 1, True),
        ):
            a = parse(("--example spring " + cmd).split())
            info, trace = evaluate(a)
            r = info["records"][0]["metrics"]
            ref = detail(
                data(BASE / (name + "_short" if name == "clock" else name + "_focus"))
            )["all_late", CASES[-1]]
            self.assertEqual(
                (info["brake_rule"], info["all_pass"], info["extra_ticks"]),
                (name, ok, n),
            )
            self.assertEqual(r["final_mit"], ref["final_mit"])
            self.assertEqual(r["packet_hash"], ref["packet_hash"])
            self.assertEqual(info["zero_observation_s"], 10)
            self.assertEqual(info["delay"], "all_late")
            self.assertFalse(info["training"] or info["hardware"])
            self.assertFalse(trace[0]["request"][-500:].any())
            if n:
                self.assertIn("20 ms", render(info))
