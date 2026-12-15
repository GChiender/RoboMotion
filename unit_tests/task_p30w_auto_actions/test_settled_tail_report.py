"""Sealed turn precision and the measured angle after handing control back."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_precision_replay
from auto_turn_report import summarize


ROOT = Path(__file__).resolve().parents[2]
TRIAL = (Path.home() / "Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z"
         / "自动补录/原地左转60度_002")


class SettledTailReport(unittest.TestCase):
    @unittest.skipUnless(TRIAL.is_dir(), "需要本地封存的 002 实录")
    def test_human_readable_report_never_calls_a_fault_stop_a_success(self):
        script = str(ROOT / "Tools/p30w_motion/auto_turn_report.py")
        fault = TRIAL.with_name("原地左转60度_004")
        run = subprocess.run([sys.executable, script, "--table", str(TRIAL), str(fault)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        output = run.stdout
        self.assertIn("回零后 1 s", output)
        self.assertIn("回零后 3 s", output)
        self.assertIn("58.458", output)
        self.assertIn("−1.542", output)
        self.assertIn("中止", output)
        self.assertIn("imu_clock_discontinuity", output)
        self.assertIn("全程保持 0/2", output)

    def test_final_hold_includes_late_failures_and_excludes_aborts_and_missing_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(5):
                test_precision_replay.RepeatabilityTest.make_trial(root, i, 5, 5, i != 3)
            def late(error, held):
                return dict(status="observed", measured_yaw_deg=5+error, error_deg=error,
                            window=dict(within_tolerance=abs(error) <= 1.),
                            hold=dict(within_tolerance=held, max_abs_error_deg=abs(error) if held else 1.2))
            tails = [late(.2, True), late(1.2, False), late(.1, False), late(.2, True),
                     dict(status="unavailable", reason="imu_clock_discontinuity")]
            with patch("auto_turn_report.measure_settled_tail", side_effect=tails):
                report = summarize([root])
        self.assertEqual([r.get("hold_status") for r in report["trials"]],
                         ["held", "outside_tolerance", "outside_tolerance", "controller_unverified", "unavailable"])
        group, = report["groups"]
        self.assertEqual(group["verified"], 4)
        self.assertEqual(group["settled_tail"]["verified_and_within_tolerance"], 2)
        self.assertEqual(group["hold"]["held"], 1)
        self.assertEqual(group["hold"]["outside_tolerance"], 2)
        self.assertEqual(group["hold"]["unavailable"], 1)
        self.assertEqual(group["hold"]["controller_unverified"], 1)
        self.assertEqual(group["hold"]["capture_count"], 1)
        self.assertAlmostEqual(group["hold"]["mean_signed_error_deg"], .5)
        self.assertAlmostEqual(group["hold"]["repeatability_stddev_deg"], .60827625)

    @unittest.skipUnless(TRIAL.is_dir(), "需要本地封存的 002 实录")
    def test_cli_keeps_the_abort_and_measures_the_later_stop(self):
        text = subprocess.check_output([sys.executable, str(ROOT / "Tools/p30w_motion/auto_turn_report.py"),
                                        str(TRIAL)], text=True)
        report = json.loads(text)
        row, = report["trials"]
        group, = report["groups"]
        self.assertEqual(row["execution_status"], "aborted")
        self.assertEqual(row["measured_yaw_basis"], "last_controller_imu")
        self.assertAlmostEqual(row["measured_yaw_deg"], 61.14208, places=4)
        self.assertEqual(row["settled_tail"]["status"], "observed")
        self.assertAlmostEqual(row["settled_tail"]["measured_yaw_deg"], 58.4575, delta=.006)
        self.assertAlmostEqual(row["settled_tail"]["error_deg"], -1.5425, delta=.006)
        self.assertFalse(row["verified"])
        self.assertEqual(group["verified"], 0)
        self.assertEqual(group["settled_tail"]["observed"], 1)
        self.assertEqual(group["settled_tail"]["within_tolerance"], 0)
        self.assertIsNone(group["settled_tail"]["repeatability_stddev_deg"])

    def test_counts_all_observed_stops_and_exposes_missing_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, good in enumerate([True, False, True]):
                test_precision_replay.RepeatabilityTest.make_trial(root, i, 5, 5, good)
            tails = [
                dict(status="observed", measured_yaw_deg=6.4, error_deg=1.4),
                dict(status="observed", measured_yaw_deg=4.8, error_deg=-0.2),
                dict(status="unavailable", reason="missing_source"),
            ]
            with patch("auto_turn_report.measure_settled_tail", side_effect=tails):
                report = summarize([root])
        group, = report["groups"]
        self.assertEqual(group["verified"], 2)
        tail = group["settled_tail"]
        self.assertEqual((tail["observed"], tail["unavailable"], tail["within_tolerance"]), (2, 1, 1))
        self.assertEqual(tail["verified_and_within_tolerance"], 0)
        self.assertAlmostEqual(tail["mean_signed_error_deg"], .6)
        self.assertAlmostEqual(tail["max_abs_error_deg"], 1.4)
        self.assertAlmostEqual(tail["repeatability_stddev_deg"], 1.13137085, places=6)
