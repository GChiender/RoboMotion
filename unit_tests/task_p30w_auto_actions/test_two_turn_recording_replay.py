"""Optional regression through the normal v2 controller, using two local sealed field trials."""

import os
from pathlib import Path
import unittest

from replay_two_turns import build

DEFAULT = Path.home() / "Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z"
SESSION = Path(os.environ.get("P30W_DUAL_REPLAY_SESSION", DEFAULT))


@unittest.skipUnless((SESSION/"自动补录/原地左转60度_003/trial.json").is_file(), "field trials unavailable")
class TwoTurnReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = build(SESSION)

    def test_replays_actual_legacy_and_v1_commands_and_endpoints(self):
        a, b = self.report["historical"]
        for row, count, terminal in ((a,133,58.4575166), (b,139,61.1531856)):
            self.assertTrue(row["exact_historical_command_sequence"])
            self.assertEqual(row["send_count"], count)
            self.assertFalse(row["controller_complete"])
            self.assertAlmostEqual(row["final_median_deg"], terminal, places=5)
            self.assertEqual(row["release_source"], "measured")

    def test_v2_cuts_between_commands_and_uses_native_window(self):
        cases = self.report["nominal"]
        self.assertEqual(len(cases), 12)
        for r in cases:
            self.assertTrue(r["controller_complete"], r)
            self.assertGreaterEqual(r["raw_window_samples"], 95)
            self.assertTrue(r["raw_window_checks_since_zero_ms"], r)
            self.assertLess(abs(r["final_error_deg"]), 1.)
            self.assertEqual((r["min_positive_send_gap_ms"],r["max_positive_send_gap_ms"]), (100.,100.))
            self.assertEqual(r["native_segments"][-1]["provenance"], "counterfactual_braking")
        for row, terminal in zip(cases[-2:], (59.537254,60.549593)):
            self.assertEqual(row["release_source"], "observed_raw_prebranch")
            self.assertEqual(row["release_tick_type"], "fine_poll")
            self.assertAlmostEqual(row["zero_after_last_positive_send_ms"], 30.)
            self.assertAlmostEqual(row["release_deg"], 61.428023, places=5)
            self.assertAlmostEqual(row["final_median_deg"], terminal, places=5)
        for r in cases[:-2]:
            self.assertEqual(r["release_source"], "counterfactual_continued_drive")
            self.assertGreater(r["release_board_delta_from_recorded_ms"],0.)

    def test_phase_and_braking_uncertainty_remain_distinct(self):
        phase=self.report["positive_arrival_delay_sensitivity"]
        self.assertEqual(len(phase),48)
        self.assertTrue(all(r["controller_complete"] for r in phase))
        variable=self.report["release_rate_proportional_tail_sensitivity"]
        self.assertEqual(len(variable),12)
        self.assertTrue(any(not r["controller_complete"] for r in variable))
        extreme = self.report["braking_amplitude_stress"]
        self.assertTrue(any("过冲" in (r["reason"] or "") for r in extreme))
        loss=self.report["near_window_imu_dropout"]
        self.assertFalse(loss["controller_complete"])
        self.assertIn("新鲜",loss["reason"])


if __name__ == "__main__":
    unittest.main()
