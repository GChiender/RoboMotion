"""Optional integration regression using the sealed 60° trial and its native data shards."""

import os
from pathlib import Path
import unittest

from replay_settled_turn import build_report


DEFAULT_TRIAL = (Path.home() / "Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z"
                 / "自动补录/原地左转60度_002")
TRIAL = Path(os.environ.get("P30W_SETTLED_REPLAY_TRIAL", DEFAULT_TRIAL))


@unittest.skipUnless(TRIAL.is_dir(), "sealed local P30W trial unavailable")
class RecordedTurn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = build_report(TRIAL)

    def test_historical_controller_and_independent_raw_tail(self):
        old = self.report["measured_baseline"]
        self.assertEqual((old["controller_complete"], old["nonzero_targets"], old["send_count"]),
                         (False, 115, 133))
        self.assertAlmostEqual(old["peak_after_zero_deg"], 61.142080, places=5)
        self.assertAlmostEqual(old["terminal_median_deg"], 58.457515, places=5)

    def test_candidate_uses_native_window_and_delays_when_unsettled_between_ticks(self):
        scenarios = self.report["donor_and_stop_tail_scenarios"]
        self.assertEqual(len(scenarios), 15)
        for r in scenarios:
            with self.subTest(donor=r["donor_start_s_since_reference"], gain=r["stopping_tail_gain"]):
                self.assertTrue(r["controller_complete"])
                self.assertLessEqual(abs(r["terminal_error_deg"]), 1.)
                self.assertTrue(r["raw_last_500ms_at_controller_acceptance"]["eligible"])
                self.assertTrue(r["attempted_native_windows_since_zero_ms"])
                if r["stopping_tail_gain"] == 1.25:
                    self.assertGreater(len(r["attempted_native_windows_since_zero_ms"]), 1)
        self.assertAlmostEqual(self.report["nominal"]["terminal_median_deg"], 59.5225, places=3)

    def test_stress_outcomes_are_not_counted_as_validated_turns(self):
        overtravel = self.report["additional_stress"][-1]
        self.assertFalse(overtravel["controller_complete"])
        self.assertIn("过冲", overtravel["reason"])
        for r in self.report["release_rate_proportional_tail_sensitivity"]:
            if abs(r["terminal_error_deg"]) > 1.:
                self.assertFalse(r["controller_complete"])
        self.assertTrue(any(abs(r["terminal_error_deg"]) > 1. for r in
                            self.report["release_rate_proportional_tail_sensitivity"]))


if __name__ == "__main__":
    unittest.main()
