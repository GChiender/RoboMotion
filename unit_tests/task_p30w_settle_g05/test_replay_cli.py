from offline_turn import parse, evaluate, render
from review import BASE, rows
from contextlib import redirect_stderr
from io import StringIO
import unittest


class Playback(unittest.TestCase):
    def test_forbid_mixing(self):
        for text in (
            "--case /tmp",
            "--case focus-00001 --mu .5",
            "--case focus-00001 --angle 1",
            "--case focus-00001 --sustained",
            "--case focus-00001 --delay nominal",
            "--case focus-00001 --tail10",
            "--case focus-00001 --hz 50",
            "--case focus-00001 --fine-stop",
            "--roundtrip 60 --fine-stop",
            "--example spring --fine-stop",
            "--angle 60 --fine-stop --hz 50",
        ):
            with (
                self.subTest(command=text),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(text.split())

    def test_replay(self):
        r, d = evaluate(parse("--case focus-00001".split()))
        self.assertEqual(r["case"], "focus-00001")
        self.assertTrue(r["matched"])
        self.assertIn("focus-00001", render(r))

    def test_optional_from_stand(self):
        args = "--angle 60 --mu .5 --delay all_4ms"
        original, _ = evaluate(parse(args.split()))
        revised, _ = evaluate(parse((args + " --fine-stop").split()))
        self.assertTrue(revised["all_pass"] and original["all_pass"])
        self.assertEqual(revised["extra_ticks"], 1)
        self.assertTrue(revised["within_one"])
        self.assertFalse(original["within_one"])
        self.assertIn("±1°", render(revised))
        ref = next(
            r
            for r in rows(BASE / "small_60.csv")
            if r["label"] == "all_4ms" and r["target"] == "60" and r["mu"] == "0.5"
        )
        self.assertEqual(revised["records"][0]["metrics"]["sha"], ref["sha"])
