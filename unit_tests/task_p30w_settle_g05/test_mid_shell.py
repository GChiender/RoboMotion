"""Exercise the local command from outside the codebase, through real JSON."""

import json
import subprocess
import unittest
from pathlib import Path

SHELL = Path(__file__).resolve().with_name("mid_case.sh")


class Command(unittest.TestCase):
    def test_external_call(self):
        p = subprocess.run(
            ["bash", str(SHELL), "--case", "139", "--mu", "0.9", "--delay", "all_4ms"],
            cwd="/tmp",
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(p.stderr)
        a = json.loads(p.stdout)
        self.assertTrue(a["matched"])
        self.assertTrue(all(a[k] is False for k in ("training", "holdout", "hardware")))
        self.assertAlmostEqual(a["angle_deg"], 3.195414901835993)
        self.assertEqual(a["case"], 139)
        self.assertEqual(a["label"], "all_4ms")
        self.assertAlmostEqual(a["goal_deg"] + a["angle_deg"], a["final_deg"])

    def test_reject_other_modes(self):
        for args in [
            ["--write"],
            ["--case", "200"],
            ["--case", "1", "--mu", "nan"],
            ["--case", "1", "--delay", "bad"],
            ["--case", "0", "--check"],
        ]:
            p = subprocess.run(
                ["bash", str(SHELL), *args], cwd="/tmp", capture_output=True, text=True
            )
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertFalse(p.stdout)
