import contextlib, io, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from offline_turn import parse, reserve, render, summary


class OfflineTests(unittest.TestCase):
    def test_report_distinguishes_zero_input_from_mechanical_rest(self):
        q = dict.fromkeys(
            "first_goal last_goal target_deg first_error gap_turn first_s active_s "
            "short_error final_deg error relative_error cycle_wz cycle_psi_dot max_xy "
            "cycle_rl_n cycle_rl_20n clips pre wheel quiet500 short_quiet".split(),
            0,
        )
        s = summary(
            "long20", 0.9, "nominal", 200, [dict(passed=False, metrics=q, gap_ms=20)]
        )
        msg = render(s)
        self.assertIn("零请求 20 ms", msg)
        self.assertIn("未静稳", msg)
        self.assertNotIn("停稳角", msg)
        self.assertIn("1.5 s", msg)
        self.assertIn("经过点", msg)

    def test_invalid_or_ambiguous_input(self):
        for args in (
            "--angle 0",
            "--angle nan",
            "--angle 1800",
            "--angle 30 --mu 0.49",
            "--angle 30 --mu nan",
            "--angle -30 --example reverse20",
            "--example reverse20 --mu 0.6",
            "--angle 10 --train",
            "--angle 10 --robot",
            "--angle 10 --hz 100",
            "",
        ):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(args.split())
        a = parse(["--angle", "-60"])
        self.assertEqual((a.hz, a.mu, a.angle), (200, 0.7, -60))

    def test_refuse_overwrite(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(FileExistsError):
                reserve(p)
            self.assertEqual(reserve(p / "trace"), p / "trace")
            self.assertIsNone(reserve(None))

    def test_no_training_or_false_success(self):
        r = summary("angle", 0.7, "nominal", 200, [{"passed": False}])
        self.assertFalse(r["training"])
        self.assertFalse(r["hardware"])
        self.assertFalse(r["all_pass"])
        self.assertFalse(summary("angle", 0.7, "nominal", 200, [])["all_pass"])
