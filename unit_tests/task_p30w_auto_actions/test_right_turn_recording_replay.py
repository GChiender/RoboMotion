"""End-to-end, sealed right-turn pair; requires the local native archives."""
import os
from pathlib import Path
import unittest

from replay_right_turns import build

DEFAULT = Path.home() / "Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z"
SESSION = Path(os.environ.get("P30W_DUAL_REPLAY_SESSION", DEFAULT))


@unittest.skipUnless((SESSION/"自动补录/原地右转60度_002/trial.json").is_file(), "field trials unavailable")
class RightTurnReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = build(SESSION)

    def test_original_commands_clock_and_independent_tail(self):
        for row, count, angle in zip(self.report["historical"], (126, 118), (-58.7362399, -57.9056958)):
            self.assertTrue(row["exact_historical_command_sequence"])
            self.assertEqual(row["send_count"], count)
            self.assertLess(abs(row["zero_virtual_host_minus_field_sdk_sent_ms"]), .001)
            self.assertFalse(row["controller_complete"])
            self.assertIn("反向", row["reason"])
            self.assertEqual(row["abort_zeros"], 6)
            self.assertAlmostEqual(row["final_median_deg"], angle, places=5)
        self.assertEqual([r["exact_field_events"] for r in self.report["historical"]],
                         [{"sent":126,"turn_imu":120,"arbiter_sample":388},
                          {"sent":118,"turn_imu":113,"arbiter_sample":366}])

    def test_replay_marks_every_branch_and_never_reuses_observed_endpoint(self):
        cases = self.report["nominal"]
        self.assertEqual(len(cases), 20)
        self.assertEqual(len({(c["drive_trial"], c["donor_s"], c["braking_trial"]) for c in cases}), 20)
        for c in cases:
            self.assertEqual(c["release_source"], "counterfactual_continued_drive")
            self.assertEqual(c["peak_and_tail_source"], "counterfactual_braking")
            self.assertLess(c["release_deg"], -60)
            self.assertGreaterEqual(c["min_nonzero_send_gap_ms"], 100)
            self.assertGreater(c["release_board_delta_from_recorded_ms"], 0)
            self.assertEqual(c["subsequent_nonzero_sends"], 0)
            tail = c["native_segments"][-1]
            self.assertEqual(c["braking_trial"], tail["source_trial"])
            self.assertEqual("counterfactual_braking", tail["provenance"])
            if c["controller_complete"]:
                self.assertGreaterEqual(c["raw_window_samples"], 95)
            else:
                self.assertTrue(c["reason"])

    def test_holdout_provenance_and_adverse_cases_remain_visible(self):
        self.assertEqual(len(self.report["arrival_delay_sensitivity"]), 80)
        self.assertEqual(len(self.report["rate_proportional_tail"]), 20)
        for row in self.report["near_window_imu_dropout"]:
            self.assertFalse(row["controller_complete"])
            self.assertIn("新鲜", row["reason"])
            self.assertEqual(row["abort_zeros"], 6)
        self.assertTrue(any(not r["controller_complete"] for r in self.report["tail_gain_stress"]))
        for rows in self.report["drive_segment_holdout"].values():
            self.assertGreaterEqual(len(rows), 5)
            for row in rows:
                self.assertLess(row["donor_board_ns"] + 1_000_000_000, row["forecast_board_ns"])

    def test_release_law_is_not_a_generalization_guarantee(self):
        for name, expected in (("nominal", 20), ("arrival_delay_sensitivity", 80)):
            summary = self.report["summary"][name]
            self.assertEqual(summary["accepted_by_controller"], expected)
            self.assertEqual(summary["final_inside_1deg"], expected)
        generalization = self.report["summary"]["rate_proportional_tail"]
        self.assertGreater(generalization["final_error_range_deg"][1], 6)
        self.assertGreater(generalization["reasons"]["IMU 检测到反向旋转"], 0)
        self.assertGreater(generalization["reasons"]["IMU 停稳角超出目标容差"], 0)
